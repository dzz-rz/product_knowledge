from schemas.query import QueryGraphStateSchema, QueryWriterSchema
from langgraph.config import get_stream_writer


async def intent_recognize(state: QueryGraphStateSchema):
    """意图识别：判断用户问的问题是否涉及本项目，有就下一个节点，没有就END结束"""
    writer = get_stream_writer()
    writer(QueryWriterSchema(node="intent_recognize", status="running"))
