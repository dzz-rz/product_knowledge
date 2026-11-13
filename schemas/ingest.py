from pathlib import Path
from typing import Annotated, Literal

from langgraph.graph import add_messages
from pydantic import BaseModel
from langchain_core.messages import BaseMessage


class IngestGraphStateSchema(BaseModel):
    """
    graph的state

    args:
    file_path:pdf路径
    md_dir:md要放到哪个文件夹下
    pdf_to_md_path:pdf变为md后存放的路径
    """

    file_path: Path
    md_dir: Path
    pdf_to_md_path: Path | None = None
    should_continue: bool = True
    error: str | None = None


class IngestGraphContextSchema(BaseModel):
    pass


class IngestWriterSchema(BaseModel):
    error: str | None = None
    node: str
    status: Literal["success", "failed", "running"]
