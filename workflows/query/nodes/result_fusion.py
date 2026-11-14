from schemas.query import QueryGraphStateSchema, QueryWriterSchema
from langgraph.config import get_stream_writer


async def result_fusion(state: QueryGraphStateSchema):
    """结果融合：把重排序后的"""
    writer = get_stream_writer()
    writer(QueryWriterSchema(node="result_fusion", status="running"))
