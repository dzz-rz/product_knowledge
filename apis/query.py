import json
import uuid

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field
from clients import milvus_client
from utils.log import log
from clients.milvus_client import MilvusManager
from extractors.product_extractor import VectorChunk, VectorProduct
from schemas.query import (
    QueryGraphContextSchema,
    QueryGraphStateSchema,
    QueryWriterSchema,
)
from workflows.query.graph import get_graph, graph_builder

router = APIRouter(prefix="/query")


class QueryData(BaseModel):
    question: str = Field(..., description="用户的提问内容", min_length=1)
    thread_id: str | None = Field(None, description="会话ID，不传就创建新的")


async def _streaming_event(query: str, thread_id: str, milvus_client):

    graph = await get_graph()
    state = QueryGraphStateSchema(query=query, messages=[HumanMessage(content=query)])
    context = QueryGraphContextSchema(
        milvus_chunk_repo=VectorChunk(client=milvus_client.client),
        milvus_product_repo=VectorProduct(client=milvus_client.client),
    )
    try:
        async for chunk in graph.astream(
            state,
            context,
            stream_mode="custom",
            config={"configurable": {"thread_id": thread_id}},
        ):
            chunk_type = chunk.get("type")
            chunk_data = chunk.get("data")
            yield f"event: {chunk_type}\ndata: {json.dumps(chunk_data,ensure_ascii=False)}\n\n"
        yield f'event: "done"\ndata: {json.dumps({'answer':'over!!!'})}\n\n'

    except Exception as e:
        log.info(f"查询错误失败:{str(e)}")
        yield f'event: "error"\ndata: {json.dumps(str(e))}\n\n'


@router.post("")
async def query_api(data: QueryData):
    """用户询问"""
    thread_id = data.thread_id or uuid.uuid4().hex

    return StreamingResponse(
        _streaming_event(data.query, thread_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
