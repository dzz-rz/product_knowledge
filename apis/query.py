import json
import uuid

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field
from clients.milvus_client import milvus_client
from clients.neo4j_client import neo4j_client
from repositories.neo4j_repo import Neo4jRepositories
from utils.log import log

from extractors.product_extractor import VectorChunk, VectorEntity, VectorProduct
from schemas.query import (
    QueryGraphContextSchema,
    QueryGraphStateSchema,
)
from workflows.query.graph import get_graph

router = APIRouter(prefix="/query")


class QueryData(BaseModel):
    question: str = Field(..., description="用户的提问内容", min_length=1)
    thread_id: str | None = Field(None, description="会话ID，不传就创建新的")


async def _streaming_event(query: str, thread_id: str, media_base_url: str):
    log.info(f"执行了吗{query}")
    graph = await get_graph()
    state = QueryGraphStateSchema(
        query=query,
        messages=[HumanMessage(content=query)],
        media_base_url=media_base_url,
        should_continue=True,
    )
    assert neo4j_client.driver is not None, "neo4j_client.driver is None"
    context = QueryGraphContextSchema(
        milvus_chunk_repo=VectorChunk(client=milvus_client.client),
        milvus_product_repo=VectorProduct(client=milvus_client.client),
        milvus_entity_repo=VectorEntity(client=milvus_client.client),
        neo4j_repo=Neo4jRepositories(neo4j_client.driver),
    )
    try:
        async for chunk in graph.astream(
            state,
            context=context,
            stream_mode="custom",
            config={"configurable": {"thread_id": thread_id}},
        ):
            # 节点有时直接写 QueryWriterSchema（Pydantic 对象），统一包成 step 事件
            if isinstance(chunk, BaseModel):
                chunk = {"type": "step", "data": chunk.model_dump()}
            elif not isinstance(chunk, dict):
                chunk = {"type": "message", "data": str(chunk)}
            chunk_type = chunk.get("type")
            chunk_data = chunk.get("data")
            yield f"event: {chunk_type}\ndata: {json.dumps(chunk_data,ensure_ascii=False)}\n\n"
        yield f'event: "done"\ndata: {json.dumps({'answer':'over!!!'})}\n\n'

    except Exception as e:
        log.info(f"查询错误失败:{str(e)}")
        yield f'event: "error"\ndata: {json.dumps(str(e))}\n\n'


@router.post("")
async def query_api(data: QueryData, request: Request):
    """用户询问"""
    thread_id = data.thread_id or uuid.uuid4().hex
    # 浏览器直连后端，用请求本身的地址拼图片代理前缀
    media_base_url = f"{str(request.base_url).rstrip('/')}/files/"

    return StreamingResponse(
        _streaming_event(data.question, thread_id, media_base_url),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
