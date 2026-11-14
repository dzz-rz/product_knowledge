from schemas.query import QueryGraphStateSchema, QueryWriterSchema
from langgraph.config import get_stream_writer


async def rrf_rank(state: QueryGraphStateSchema):
    """rrf融合排序：把hyde检索和网络搜索的答案进行融合重排"""
    writer = get_stream_writer()
    writer(QueryWriterSchema(node="rrf_rank", status="running"))
