"""Load all settings from .env."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Groq (chat)
    groq_api_key: str = ''
    chat_model: str = 'openai/gpt-oss-120b'

    # Pinecone (embeddings and vector store)
    embed_model: str = 'llama-text-embed-v2'
    embed_dim: int = 1024
    pinecone_api_key: str = ''
    pinecone_index: str = 'multi-agent-support'
    pinecone_cloud: str = 'aws'
    pinecone_region: str = 'us-east-1'

    # PostgreSQL
    database_url: str = ''

    # Observability (optional)
    rius_api_key: str = ''
    rius_service_name: str = 'multi-agent-support'
    rius_capture_content: bool = False

    # Guardrails
    enable_nemo: bool = True

    # Needed to approve or reject refunds
    approval_password: str = ''

    model_config = SettingsConfigDict(env_file='.env', extra='ignore')


settings = Settings()