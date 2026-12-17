from agents.chain import astream_llm
from conf import app_config
from schemas.query import QueryGraphStateSchema, QuerySourceInfo, QueryWriterSchema
from langgraph.config import get_stream_writer

from utils.log import log
from workflows.query.stream_events import (
    answer_delta_event,
    step_event,
    source_url_event,
)
from langchain.messages import AIMessage


def _minio_object_prefix() -> str:
    endpoint = app_config.minio.endpoint
    if not endpoint.startswith(("http://", "https://")):
        endpoint = f"http://{endpoint}"
    return f"{endpoint.rstrip('/')}/{app_config.minio.bucket_name}/"


def _rewrite_minio_urls(text: str | None, media_base_url: str) -> str | None:
    """把切片里的 MinIO 直链改写成后端图片代理地址。

    桶是私有的，浏览器直接加载 MinIO URL 会 403；
    改成 {后端}/files/<object_name> 后由后端带签名读取。
    """
    if not text:
        return text
    return text.replace(_minio_object_prefix(), media_base_url)


async def result_fusion(state: QueryGraphStateSchema):
    """结果融合：把重排序后的结果发给大模型，让大模型生成最终答案"""
    writer = get_stream_writer()
    writer(step_event(QueryWriterSchema(node="result_fusion", status="running")))

    assert state.products is not None, "state.products is None"
    products = [product.product_name for product in state.products]
    messages = [
        {"role": message.type, "content": message.content} for message in state.messages
    ]
    # 把pydantic模型转为字典
    assert state.rerank_chunks is not None
    chunks = [chunk.model_dump() for chunk in state.rerank_chunks]

    # 图片直链 -> 后端代理地址（否则浏览器加载会 403）
    if state.media_base_url:
        for chunk in chunks:
            chunk["content"] = _rewrite_minio_urls(
                chunk.get("content"), state.media_base_url
            )

    sources: list[QuerySourceInfo] = []
    for chunk in state.rerank_chunks:
        url = chunk.url if chunk.source == "web" else chunk.file_url
        if state.media_base_url:
            # 文件来源也走代理，否则点击后会 403
            url = _rewrite_minio_urls(url, state.media_base_url)
        title = (chunk.url or "") if chunk.source == "web" else (chunk.file_name or "")
        sources.append(
            QuerySourceInfo(
                title=title,
                url=url or "",
                source="web" if chunk.source == "web" else "file",
            )
        )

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
