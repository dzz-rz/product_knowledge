from agents.chain import astream_llm
from schemas.query import QueryGraphStateSchema, QuerySourceInfo, QueryWriterSchema
from langgraph.config import get_stream_writer

from utils.log import log
from workflows.query.stream_events import (
    answer_delta_event,
    step_event,
    source_url_event,
)
from langchain.messages import AIMessage


async def result_fusion(state: QueryGraphStateSchema):
    """结果融合：把重排序后的结果发给大模型，让大模型生成最终答案"""
    writer = get_stream_writer()
    writer(step_event(QueryWriterSchema(node="result_fusion", status="running")))

    assert state.products is not None, "state.products is None"
    products = [product["product_name"] for product in state.products]
    messages = [
        {"role": message.type, "content": message.content} for message in state.messages
    ]
    # 把pydantic模型转为字典
    assert state.rerank_chunks is not None
    chunks = [chunk.model_dump() for chunk in state.rerank_chunks]

    sources: list[QuerySourceInfo] = [
        QuerySourceInfo(
            title=chunk.url if chunk.source == "web" else chunk.file_name,
            url=chunk.url if chunk.source == "web" else chunk.file_url,
            source="web" if chunk.source == "web" else "file",
        )
        for chunk in state.rerank_chunks
    ]

    writer(source_url_event(sources))
    final_answer = ""
    async for delta in astream_llm(
        "result_generate",
        {
            "chunks": chunks,
            "messages": messages,
            "product_names": products,
            "query": state.rewritten_query,
        },
    ):
        final_answer += delta
        writer(answer_delta_event(delta))
        if delta == "":
            break

    writer(step_event(QueryWriterSchema(node="result_fusion", status="success")))
    log.info(final_answer)
    return {"should_continue": True, "messages": [AIMessage(content=final_answer)]}
