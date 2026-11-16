import json

from agents.chain import ainvoke_llm_json
from schemas.query import QueryGraphStateSchema, QueryWriterSchema
from langgraph.config import get_stream_writer
from utils.log import log


async def intent_recognize(state: QueryGraphStateSchema):
    """意图识别：判断用户问的问题是否涉及本项目，有就下一个节点，没有就END结束"""
    writer = get_stream_writer()
    writer(QueryWriterSchema(node="intent_recognize", status="running"))
    try:
        resp = await ainvoke_llm_json(
            "intent_recognize_prompt",
            {
                "query": state.query,
                "messages": state.messages,
            },
        )
        log.info(resp)
        writer(QueryWriterSchema(node="intent_recognize", status="success"))
        return {"should_continue": resp.get("should_continue", False)}
    except Exception as e:
        writer(
            QueryWriterSchema(node="intent_recognize", status="failed", error=str(e))
        )
        return {"should_continue": False, "error": str(e)}
