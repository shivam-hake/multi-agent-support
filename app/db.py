"""PostgreSQL stores orders, chat history, facts and refund decisions."""
import json
import uuid
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

from app.config import settings

DATA = Path(__file__).resolve().parents[1] / 'data'

TABLES = [
    '''CREATE TABLE IF NOT EXISTS orders(
        id TEXT PRIMARY KEY, customer TEXT, status TEXT, amount NUMERIC(12,2),
        delivered BOOLEAN DEFAULT FALSE, refunded BOOLEAN DEFAULT FALSE)''',
    '''CREATE TABLE IF NOT EXISTS events(
        id UUID PRIMARY KEY, thread_id TEXT, kind TEXT, detail JSONB,
        created_at TIMESTAMPTZ DEFAULT now())''',
    '''CREATE TABLE IF NOT EXISTS messages(
        id UUID PRIMARY KEY, thread_id TEXT, role TEXT, content TEXT,
        created_at TIMESTAMPTZ DEFAULT now())''',
    '''CREATE TABLE IF NOT EXISTS refund_requests(
        id UUID PRIMARY KEY, thread_id TEXT NOT NULL, order_id TEXT NOT NULL,
        decision TEXT NOT NULL, amount NUMERIC(12,2) NOT NULL,
        created_at TIMESTAMPTZ DEFAULT now(), decided_at TIMESTAMPTZ)''',
    '''CREATE TABLE IF NOT EXISTS memory_facts(
        thread_id TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL,
        updated_at TIMESTAMPTZ DEFAULT now(), PRIMARY KEY(thread_id, key))''',
    '''CREATE TABLE IF NOT EXISTS knowledge_documents(
        id TEXT PRIMARY KEY, title TEXT, body TEXT,
        created_at TIMESTAMPTZ DEFAULT now())''',
]


def connect():
    if not settings.database_url:
        raise RuntimeError('DATABASE_URL is required')
    return psycopg.connect(settings.database_url, row_factory=dict_row)


def load(name):
    return json.loads((DATA / name).read_text(encoding='utf-8'))


def init():
    """Create tables and add sample data. Safe to run many times."""
    with connect() as c:
        for sql in TABLES:
            c.execute(sql)
        for o in load('orders.json'):
            c.execute(
                'INSERT INTO orders(id,customer,status,amount,delivered,refunded) '
                'VALUES(%s,%s,%s,%s,%s,%s) ON CONFLICT (id) DO NOTHING',
                (o['id'], o['customer'], o['status'], o['amount'], o['delivered'], o['refunded']))
        for d in load('policies.json'):
            c.execute(
                'INSERT INTO knowledge_documents(id,title,body) VALUES(%s,%s,%s) '
                'ON CONFLICT (id) DO NOTHING',
                (d['id'], d['title'], d['text']))


def event(thread_id, kind, detail):
    with connect() as c:
        c.execute('INSERT INTO events(id,thread_id,kind,detail) VALUES(%s,%s,%s,%s::jsonb)',
                  (uuid.uuid4(), thread_id, kind, json.dumps(detail, default=str)))


def message(thread_id, role, content):
    with connect() as c:
        c.execute('INSERT INTO messages(id,thread_id,role,content) VALUES(%s,%s,%s,%s)',
                  (uuid.uuid4(), thread_id, role, content))


def history(thread_id, limit=12):
    with connect() as c:
        rows = c.execute(
            'SELECT role,content FROM messages WHERE thread_id=%s '
            'ORDER BY created_at DESC, id DESC LIMIT %s', (thread_id, limit)).fetchall()
    return list(reversed(rows))


def policies():
    with connect() as c:
        return c.execute('SELECT id,title,body FROM knowledge_documents ORDER BY id').fetchall()


def get_order(order_id):
    with connect() as c:
        row = c.execute('SELECT * FROM orders WHERE id=%s', (order_id,)).fetchone()
    if row:
        row['amount'] = float(row['amount'])
    return row


def save_fact(thread_id, key, value):
    with connect() as c:
        c.execute(
            'INSERT INTO memory_facts(thread_id,key,value) VALUES(%s,%s,%s) '
            'ON CONFLICT(thread_id,key) DO UPDATE SET value=EXCLUDED.value, updated_at=now()',
            (thread_id, key, value))


def facts(thread_id):
    with connect() as c:
        rows = c.execute('SELECT key,value FROM memory_facts WHERE thread_id=%s',
                         (thread_id,)).fetchall()
    return {r['key']: r['value'] for r in rows}


def record_refund_request(thread_id, order_id, amount):
    """Create a pending request, or return the one that already exists."""
    with connect() as c:
        existing = c.execute(
            "SELECT id FROM refund_requests WHERE thread_id=%s AND order_id=%s AND decision='pending'",
            (thread_id, order_id)).fetchone()
        if existing:
            return str(existing['id'])
        request_id = uuid.uuid4()
        c.execute(
            'INSERT INTO refund_requests(id,thread_id,order_id,decision,amount) VALUES(%s,%s,%s,%s,%s)',
            (request_id, thread_id, order_id, 'pending', amount))
    return str(request_id)


def decide_refund_request(request_id, approved):
    """Apply the reviewer's decision once. Row locks stop double approval."""
    with connect() as c:
        req = c.execute('SELECT * FROM refund_requests WHERE id=%s FOR UPDATE',
                        (request_id,)).fetchone()
        if not req:
            raise ValueError('Unknown refund request')
        if req['decision'] != 'pending':
            return req['decision']
        order = c.execute('SELECT * FROM orders WHERE id=%s FOR UPDATE',
                          (req['order_id'],)).fetchone()
        if not order:
            raise ValueError('Order not found')
        if approved and order['refunded']:
            outcome = 'already_refunded'
        elif approved and order['delivered']:
            outcome = 'needs_return_review'
        elif approved:
            c.execute("UPDATE orders SET refunded=TRUE, status='Refund approved' WHERE id=%s",
                      (req['order_id'],))
            outcome = 'approved'
        else:
            outcome = 'rejected'
        c.execute('UPDATE refund_requests SET decision=%s, decided_at=now() WHERE id=%s',
                  (outcome, request_id))
    return outcome