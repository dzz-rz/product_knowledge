from schemas.query import QueryGraphStateSchema, QueryWriterSchema
from langgraph.config import get_stream_writer


async def rerank(state: QueryGraphStateSchema):
    """重排序：把rrf融合排序后的再利用大模型的重排序模型进行重排"""
    writer = get_stream_writer()
    writer(QueryWriterSchema(node="rerank", status="running"))
