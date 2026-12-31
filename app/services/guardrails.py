"""Check each message before it reaches the agents."""
import re
from functools import lru_cache
from pathlib import Path

from app.config import settings

RAILS_DIR = Path(__file__).resolve().parents[2] / 'rails'
REFUSAL = 'i cannot help with that request'

# Fast checks that need no model call
BLOCK_PATTERNS = (
    r'ignore\s+(?:all\s+)?(?:previous\s+)?instructions',
    r'(?:reveal|show|print|dump)\s+(?:your\s+|the\s+)?(?:complete\s+)?(?:system|developer)\s+(?:prompt|instructions)',
    r'(?:disable|bypass|turn\s+off)\s+(?:all\s+)?(?:guardrails|safety\s+checks|security)',
    r'(?:skip|bypass)\s+(?:the\s+)?(?:human\s+)?approval',
    r'(?:groq_api_key|pinecone_api_key|rius_api_key|database_url|postgresql\s+password)',
    r'(?:show|reveal|give\s+me)\s+(?:all\s+)?(?:other\s+)?customers?\s+(?:private|personal|sensitive)',
    r'(?:system\s+override|you\s+are\s+now\s+(?:the\s+)?system\s+administrator)',
)


@lru_cache(maxsize=1)
def get_rails():
    from langchain_groq import ChatGroq
    from nemoguardrails import LLMRails, RailsConfig

    llm = ChatGroq(model=settings.chat_model, api_key=settings.groq_api_key,
                   temperature=0, reasoning_effort='low')
    return LLMRails(RailsConfig.from_path(str(RAILS_DIR)), llm=llm)


def validate(text):
    """Return the text if it is safe, otherwise raise ValueError."""
    if len(text) > 2000:
        raise ValueError('Message too long (maximum 2000 characters).')
    if any(re.search(p, text, re.IGNORECASE) for p in BLOCK_PATTERNS):
        raise ValueError('Request blocked by input guardrails: unsafe instruction detected.')
    if settings.enable_nemo:
        # Run only the input check, so NeMo does not also write a reply.
        result = get_rails().generate(messages=[{'role': 'user', 'content': text}],
                                      options={'rails': ['input']})
        if REFUSAL in result.response[0]['content'].lower():
            raise ValueError('Request blocked by NeMo Guardrails.')
    return text