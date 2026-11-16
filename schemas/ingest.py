from pathlib import Path
from typing import Annotated, Any, Literal

from langgraph.graph import add_messages
from pydantic import BaseModel, ConfigDict
from langchain_core.messages import BaseMessage

# from extractors.entity_extractor import VectorEntity


class IngestMdChunkSchema(BaseModel):
    """文档切分后"""

    file_url: str
    title: str
    file_name: str
    content: str
    header_chunk_index: int
    entity_name: str | None = None
    dense_vector: list[float] | None = None
    sparse_vector: dict[int, float] | None = None


class VectorEntityInsertSchema(BaseModel):
    """插入实体表的结构"""

    file_url: str
    file_name: str
    entity_name: str
    dense_vector: list[float] | None = None
    sparse_vector: dict[int, float] | None = None
    # {
    #   1:0.34,
    #   4:1.2
    # }


class VectorEntitySearchSchema(BaseModel):
    """实体向量查询后返回的格式"""

    id: int
    distance: float
    entity_name: str


class IngestGraphStateSchema(BaseModel):
    """
    graph的state

    args:
    file_path:pdf路径
    md_dir:md要放到哪个文件夹下
    pdf_to_md_path:pdf变为md后存放的路径
    md_content:处理md图片后新的md内容
    entity_name:chunk进行实体识别后返回的实体名称
    """

    file_url: str
    file_path: Path
    md_dir: Path
    pdf_to_md_path: Path | None = None
    md_content: str | None = None
    md_chunks: list[IngestMdChunkSchema] | None = None
    entity_name: str | None = None
    should_continue: bool = True
    error: str | None = None


class IngestGraphContextSchema(BaseModel):
    """保存一些不会经常变化的对象"""

    milvus_entity_repo: Any
    milvus_chunk_repo: Any
    # 允许非pydantic类型
    model_config = ConfigDict(arbitrary_types_allowed=True)


class IngestWriterSchema(BaseModel):
    error: str | None = None
    node: str
    status: Literal["success", "failed", "running"]
