from schemas.query import QueryGraphStateSchema, QueryWriterSchema
from langgraph.config import get_stream_writer


async def web_search(state: QueryGraphStateSchema):
    """网络检索：从网络中找到该问题的答案"""
    writer = get_stream_writer()
    writer(QueryWriterSchema(node="web_search", status="running"))
