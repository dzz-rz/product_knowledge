from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import UUID

from langgraph.graph import add_messages
from pydantic import BaseModel, ConfigDict
from langchain_core.messages import BaseMessage

# from extractors.product_extractor import VectorProduct


class IngestMdChunkSchema(BaseModel):
    """文档切分后"""

    file_url: str
    title: str
    file_name: str
    content: str
    chunk_id: UUID
    header_chunk_index: int
    product_name: str | None = None
    dense_vector: list[float] | None = None
    sparse_vector: dict[int, float] | None = None


class VectorProductInsertSchema(BaseModel):
    """插入产品表的结构"""

    file_url: str
    file_name: str
    product_name: str
    dense_vector: list[float] | None = None
    sparse_vector: dict[int, float] | None = None
    # {
    #   1:0.34,
    #   4:1.2
    # }


class VectorProductSearchSchema(BaseModel):
    """产品向量查询后返回的格式"""

    id: int
    distance: float
    product_name: str


class IngestGraphStateSchema(BaseModel):
    """
    graph的state

    args:
    file_path:pdf路径
    md_dir:md要放到哪个文件夹下
    pdf_to_md_path:pdf变为md后存放的路径
    md_content:处理md图片后新的md内容
    product_name:chunk进行产品识别后返回的产品名称
    """

    file_url: str
    file_path: Path
    md_dir: Path
    pdf_to_md_path: Path | None = None
    md_content: str | None = None
    md_chunks: list[IngestMdChunkSchema] | None = None
    product_name: str | None = None
    should_continue: bool = True
    error: str | None = None


class IngestGraphContextSchema(BaseModel):
    """保存一些不会经常变化的对象"""

    milvus_product_repo: Any
    milvus_chunk_repo: Any
    milvus_entity_repo: Any
    # 允许非pydantic类型
    model_config = ConfigDict(arbitrary_types_allowed=True)


class IngestWriterSchema(BaseModel):
    error: str | None = None
    node: str
    status: Literal["success", "failed", "running"]
