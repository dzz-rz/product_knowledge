from schemas.query import QueryGraphStateSchema, QueryWriterSchema
from langgraph.config import get_stream_writer


async def entity_extract(state: QueryGraphStateSchema):
    """实体识别,从query中抽取关键实体"""
    writer = get_stream_writer()
    writer(QueryWriterSchema(node="entity_extract", status="running"))
