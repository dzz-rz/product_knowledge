import json

from agents.chain import ainvoke_llm_json
from schemas.query import QueryGraphStateSchema, QueryWriterSchema
from langgraph.config import get_stream_writer


async def entity_extract(state: QueryGraphStateSchema):
    """实体识别,从query中抽取关键实体"""
    writer = get_stream_writer()
    writer(QueryWriterSchema(node="entity_extract", status="running"))

    try:
        resp = await ainvoke_llm_json(
            "entity_extract_prompt", {"messages": state.messages, "query": state.query}
        )
        # json变为对象 loads / 对象变json用 dumps
        data_dict = json.loads(resp)

        writer(QueryWriterSchema(node="entity_extract", status="success"))
        return {
            "should_continue": True,
            "normalized_query": data_dict["normalized_query"],
            "entities": data_dict["entities"],
        }
    except Exception as e:
        writer(QueryWriterSchema(node="entity_extract", status="failed", error=str(e)))
        return {"should_continue": False, "error": str(e)}
