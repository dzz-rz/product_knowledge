from schemas.query import QueryGraphStateSchema, QueryWriterSchema
from langgraph.config import get_stream_writer


async def hyde_retrieve(state: QueryGraphStateSchema):
    """hyde检索：先让大模型生成一段假设性的答案，然后把这个放到向量中检索"""
    writer = get_stream_writer()
    writer(QueryWriterSchema(node="hyde_retrieve", status="running"))
