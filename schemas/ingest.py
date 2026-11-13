from pathlib import Path
from typing import Annotated, Literal

from langgraph.graph import add_messages
from pydantic import BaseModel
from langchain_core.messages import BaseMessage


class IngestMdChunkSchema(BaseModel):
    """文档切分后"""

    title: str
    file_name: str
    content: str
    header_chunk_index: int


class IngestGraphStateSchema(BaseModel):
    """
    graph的state

    args:
    file_path:pdf路径
    md_dir:md要放到哪个文件夹下
    pdf_to_md_path:pdf变为md后存放的路径
    md_content:处理md图片后新的md内容
    """

    file_path: Path
    md_dir: Path
    pdf_to_md_path: Path | None = None
    md_content: str | None = None
    md_chunks: list[IngestMdChunkSchema] | None = None
    should_continue: bool = True
    error: str | None = None


class IngestGraphContextSchema(BaseModel):
    pass


class IngestWriterSchema(BaseModel):
    error: str | None = None
    node: str
    status: Literal["success", "failed", "running"]
