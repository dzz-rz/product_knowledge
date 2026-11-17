import json
import os
from pathlib import Path
import tempfile
import uuid

from fastapi.responses import StreamingResponse
from clients.milvus_client import MilvusManager
from extractors.entity_extractor import VectorChunk, VectorEntity
from schemas.ingest import (
    IngestGraphContextSchema,
    IngestGraphStateSchema,
    IngestWriterSchema,
)
from schemas.query import QueryWriterSchema
from utils.log import log
import aiofiles
from fastapi import APIRouter, File, UploadFile

from clients.minio_client import PureHTTPMinioClient
from workflows.ingest.graph import builder
from workflows.query.stream_events import step_event

router = APIRouter(prefix="/ingest")


async def _streaming_event(
    file_path: Path,
    md_dir: str,
    file_url: str,
    object_name: str,
    file_name: str,
    milvus_client,
):
    """SSE生成器"""
    try:
        graph = builder().compile()
        context = IngestGraphContextSchema(
            milvus_chunk_repo=VectorChunk(client=milvus_client.client),
            milvus_entity_repo=VectorEntity(client=milvus_client.client),
        )
        state = IngestGraphStateSchema(
            file_path=file_path,
            md_dir=md_dir,
            file_url=file_url,
        )
        async for chunk in graph.astream(state, context=context, stream_mode="custom"):
            if isinstance(chunk, IngestWriterSchema):
                # 变成字符串返回给前端，固定写法
                yield f"event: 'step'\ndata: {chunk.model_dump_json(ensure_ascii=False)}\n\n"

        # 发送完成事件
        yield f"event: 'done'\ndata: {json.dumps({'file_name':file_name,'object_name':object_name},ensure_ascii=False)}\n\n"
    except Exception as e:
        log.error(f"执行提取文档agent失败:错误是{str(e)}")
        yield f"event: 'error'\ndata: {json.dumps({'message':str(e)},ensure_ascii=False)}\n\n"


@router.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """
    上传文件
    file:文件
    """

    # 文件地址，文件路径，下载地址
    # 1.文件名称
    file_name = file.filename or "unknown"
    file_ids = uuid.uuid4().hex

    object_name = f"pdfs/{file_ids}/{file_name}"

    # 2.下载地址，就下载到 临时文件，然后直接上传minio
    # C:\Users\Lotso\AppData\Local\Temp
    temp_dir = Path(tempfile.mkdtemp())  # 临时文件地址生成
    local_path = temp_dir / file_name

    markdown_dir = temp_dir / "markdown"
    markdown_dir.mkdir(parents=True, exist_ok=True)

    # 读 pdf
    try:
        async with aiofiles.open(local_path, "wb") as fp:
            content = await file.read()
            await fp.write(content)

        # 上传到minio
        minio_client = PureHTTPMinioClient()
        file_url = await minio_client.upload_file(local_path, object_name)
        log.info(file_url)
    except Exception as e:
        log.error(f"文件上传失败:{str(e)}")
        raise

    milvus_client = MilvusManager()
    await milvus_client.startup()
    # 流式返回ingest agent执行的情况，因为要把节点情况也要给前端返回
    # 一般情况下，使用StreamingResponse返回数据，都是通过一个函数来yield
    return StreamingResponse(
        _streaming_event(
            file_url=file_url,
            md_dir=markdown_dir,
            file_name=file_name,
            file_path=local_path,
            object_name=object_name,
            milvus_client=milvus_client,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
