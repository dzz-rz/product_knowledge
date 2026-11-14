from schemas.query import QueryGraphStateSchema, QueryWriterSchema
from langgraph.config import get_stream_writer


async def vector_retrieve(state: QueryGraphStateSchema):
    """向量检索：把抽取的实体进行向量化再检索"""
    writer = get_stream_writer()
    writer(QueryWriterSchema(node="vector_retrieve", status="running"))
