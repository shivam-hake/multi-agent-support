"""Chat model used by the agents."""
from functools import lru_cache

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from app.config import settings


@lru_cache(maxsize=1)
def chat_model():
    """Create the model once and reuse it."""
    if not settings.groq_api_key:
        raise RuntimeError('GROQ_API_KEY is required')
    return ChatGroq(model=settings.chat_model, api_key=settings.groq_api_key, temperature=0)


def respond(system, question):
    """Send instructions and a question, and return the reply as text."""
    output = chat_model().invoke([SystemMessage(content=system), HumanMessage(content=question)])
    return output.content.strip()