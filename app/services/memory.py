"""Policy search and customer memory, stored in Pinecone."""
import hashlib
import time
from functools import lru_cache

from langchain_core.embeddings import Embeddings
from pinecone import Pinecone, ServerlessSpec

from app.config import settings


@lru_cache(maxsize=1)
def client():
    if not settings.pinecone_api_key:
        raise RuntimeError('PINECONE_API_KEY is required')
    return Pinecone(api_key=settings.pinecone_api_key)


class PineconeHostedEmbeddings(Embeddings):
    """LangChain wrapper around Pinecone's hosted embedding model."""

    def _embed(self, texts, input_type):
        result = client().inference.embed(
            model=settings.embed_model,
            inputs=texts,
            parameters={'input_type': input_type, 'truncate': 'END',
                        'dimension': settings.embed_dim})
        return [item['values'] for item in result]

    def embed_documents(self, texts):
        return self._embed(texts, 'passage')

    def embed_query(self, text):
        return self._embed([text], 'query')[0]


embeddings = PineconeHostedEmbeddings()


@lru_cache(maxsize=1)
def index():
    """Return the Pinecone index, creating it on first use."""
    pc = client()
    name = settings.pinecone_index
    if name not in pc.list_indexes().names():
        pc.create_index(name=name, dimension=settings.embed_dim, metric='cosine',
                        spec=ServerlessSpec(cloud=settings.pinecone_cloud,
                                            region=settings.pinecone_region))
    for _ in range(60):
        info = pc.describe_index(name)
        if info.dimension != settings.embed_dim:
            raise RuntimeError(f'Pinecone index has dimension {info.dimension}; '
                               f'expected {settings.embed_dim}')
        if info.status.get('ready'):
            return pc.Index(name)
        time.sleep(2)
    raise RuntimeError('Pinecone index not ready within 120 seconds')


def seed_policies(docs):
    contents = [f"{d['title']}\n{d['body']}" for d in docs]
    vectors = embeddings.embed_documents(contents)
    index().upsert(
        vectors=[{'id': str(d['id']), 'values': v,
                  'metadata': {'text': text, 'title': d['title']}}
                 for d, text, v in zip(docs, contents, vectors)],
        namespace='company-policy')
    return {'indexed': len(docs), 'namespace': 'company-policy'}


def search_policies(question, top_k=4):
    result = index().query(vector=embeddings.embed_query(question), top_k=top_k,
                           include_metadata=True, namespace='company-policy')
    return [m.metadata['text'] for m in result.matches if m.metadata]


def upsert_fact(thread_id, key, value):
    """The same thread and key give the same ID, so a new value replaces the old one."""
    text = f'{key}: {value}'
    vector_id = hashlib.sha256(f'{thread_id}:{key}'.encode()).hexdigest()
    index().upsert(
        vectors=[{'id': vector_id, 'values': embeddings.embed_documents([text])[0],
                  'metadata': {'text': text, 'thread_id': thread_id, 'key': key}}],
        namespace='customer-memory')


def search_memories(thread_id, question, top_k=5):
    """Search only this conversation's facts."""
    result = index().query(vector=embeddings.embed_query(question), top_k=top_k,
                           include_metadata=True, namespace='customer-memory',
                           filter={'thread_id': {'$eq': thread_id}})
    return [m.metadata['text'] for m in result.matches if m.metadata]