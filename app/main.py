"""FastAPI backend: chat, human approval and inspection endpoints."""
import logging
import secrets
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import rius
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, Field

from app.agents.workflow import build
from app.config import settings
from app.db import connect, event, facts, history, init, message, policies, save_fact
from app.services.facts import extract_facts
from app.services.guardrails import validate
from app.services.memory import seed_policies, upsert_fact

BASE = Path(__file__).parent
log = logging.getLogger(__name__)
templates = Jinja2Templates(directory=BASE / 'templates')
workflow = None


@asynccontextmanager
async def lifespan(app):
    """Runs once when the server starts, and again when it stops."""
    global workflow
    init()
    if settings.rius_api_key:
        rius.init(api_key=settings.rius_api_key, service_name=settings.rius_service_name,
                  capture_content=settings.rius_capture_content)
    # A pool replaces connections that Neon closes while the app is idle.
    with ConnectionPool(settings.database_url, min_size=1, max_size=5,
                        check=ConnectionPool.check_connection,
                        kwargs={'autocommit': True, 'prepare_threshold': 0,
                                'row_factory': dict_row}) as pool:
        checkpointer = PostgresSaver(pool)
        checkpointer.setup()
        workflow = build(checkpointer)
        event('system', 'knowledge_seeded', seed_policies(policies()))
        yield


app = FastAPI(title='Enterprise Multi-Agent Support', lifespan=lifespan)
app.mount('/static', StaticFiles(directory=BASE / 'static'), name='static')


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    thread_id: str | None = None


class ApprovalRequest(BaseModel):
    thread_id: str
    approved: bool


def config_for(thread_id):
    return {'configurable': {'thread_id': thread_id}}


def view(thread_id):
    """Turn the graph's current state into an API response."""
    state = workflow.get_state(config_for(thread_id))
    if state.interrupts:
        return {'thread_id': thread_id, 'status': 'approval_required',
                'approval': state.interrupts[0].value}
    return {'thread_id': thread_id, 'status': 'completed',
            'answer': state.values.get('answer', 'No response available.')}


@app.get('/')
def home(request: Request):
    return templates.TemplateResponse(request, 'index.html', {})


@app.post('/api/chat')
@rius.observe
def chat(req: ChatRequest):
    thread_id = req.thread_id or str(uuid.uuid4())
    if req.thread_id and workflow.get_state(config_for(thread_id)).interrupts:
        raise HTTPException(409, 'Resolve pending human approval before sending another message.')
    try:
        try:
            validate(req.question)
        except ValueError as e:
            event(thread_id, 'guardrail_blocked', {'reason': str(e)})
            return {'thread_id': thread_id, 'status': 'completed',
                    'answer': 'I cannot help with that request.'}
        for key, value in extract_facts(req.question).items():
            upsert_fact(thread_id, key, value)
            save_fact(thread_id, key, value)
        message(thread_id, 'user', req.question)
        workflow.invoke({'question': req.question, 'thread_id': thread_id}, config_for(thread_id))
        result = view(thread_id)
        if result['status'] == 'completed':
            message(thread_id, 'assistant', result['answer'])
        return result
    except Exception as e:
        log.exception('Chat workflow failed')
        event(thread_id, 'error', {'error_type': type(e).__name__, 'message': str(e)[:300]})
        raise HTTPException(500, 'Workflow failed; check the server logs.')


def require_reviewer(x_approval_password: str = Header(default='')):
    """Allow approvals only with the correct reviewer password."""
    expected = settings.approval_password
    if not expected or not secrets.compare_digest(x_approval_password.encode(), expected.encode()):
        raise HTTPException(403, 'Wrong reviewer password')


@app.post('/api/approve', dependencies=[Depends(require_reviewer)])
@rius.observe
def approve(req: ApprovalRequest):
    if not workflow.get_state(config_for(req.thread_id)).interrupts:
        raise HTTPException(409, 'No pending approval for this case')
    try:
        workflow.invoke(Command(resume={'approved': req.approved}), config_for(req.thread_id))
    except Exception:
        log.exception('Approval workflow failed')
        raise HTTPException(500, 'Approval failed; check the server logs.')
    result = view(req.thread_id)
    if result['status'] == 'completed':
        message(req.thread_id, 'assistant', result['answer'])
    return result


# The endpoints below have no login. Protect or remove them before real use.

def query(sql, params=()):
    with connect() as c:
        return c.execute(sql, params).fetchall()


@app.get('/api/health')
def health():
    return {'ok': workflow is not None, 'index': settings.pinecone_index,
            'semantic_memory_namespace': 'customer-memory'}


@app.get('/api/knowledge')
def knowledge():
    return {'documents': [{'id': d['id'], 'title': d['title']} for d in policies()],
            'source': 'pinecone'}


@app.get('/api/orders')
def orders():
    rows = query('SELECT id,status,amount,refunded FROM orders ORDER BY id')
    return {'orders': [dict(r, amount=float(r['amount'])) for r in rows]}


@app.get('/api/history/{thread_id}')
def conversation_history(thread_id: str):
    return history(thread_id)


@app.get('/api/memory/{thread_id}')
def memory_info(thread_id: str):
    return {'thread_id': thread_id, 'facts': facts(thread_id),
            'namespace': 'customer-memory', 'index': settings.pinecone_index}


@app.get('/api/events/{thread_id}')
def events(thread_id: str):
    return query('SELECT kind,detail,created_at FROM events WHERE thread_id=%s '
                 'ORDER BY created_at', (thread_id,))


@app.get('/api/refund-requests/{thread_id}')
def refund_requests(thread_id: str):
    rows = query('SELECT id,order_id,decision,amount,created_at,decided_at FROM refund_requests '
                 'WHERE thread_id=%s ORDER BY created_at DESC', (thread_id,))
    return [dict(r, amount=float(r['amount'])) for r in rows]