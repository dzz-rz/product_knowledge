from dataclasses import dataclass
from typing import Annotated, Any, Literal, Optional
from uuid import UUID

from langgraph.graph import add_messages
from pydantic import BaseModel, ConfigDict
from langchain_core.messages import BaseMessage

from schemas.ingest import VectorProductSearchSchema

# from extractors.product_extractor import VectorChunk, VectorEntity, VectorProduct


class VectorChunkSearchSchema(BaseModel):
    """查询chunk返回的结构"""

    id: int
    distance: float
    title: str
    file_url: str
    file_name: str
    chunk_id: UUID
    product_name: str
    content: str
    header_chunk_index: int | None = None


class WebSearchChunkSchema(BaseModel):
    """网络搜索返回chunk"""

    id: int
    snippet: str
    url: str
    title: str


class QueryRerankChunksSchema(BaseModel):
    """重排序"""

    source: Literal["embedding", "web"]  # 来源
    snippet: str | None = None
    url: str | None = None
    distance: float | None = None
    title: str | None = None
    file_url: str | None = None
    file_name: str | None = None
    product_name: str | None = None
    content: str | None = None
    header_chunk_index: int | None = None
    rerank_score: Optional[float] = None  # 重排序后的分数


class QueryGraphStateSchema(BaseModel):
    """
    rewritten_query:产品识别后返回的正规化的问题
    products:产品识别后返回的产品
    vectors_chunks:向量检索后返回的满足条件的chunks块
    hyde_chunks:hyde检索后返回的满足条件的chunks块
    web_search_results:网络搜索返回的结果
    rrf_results:rrf算法后的结果
    rerank_chunks:重排序后的结果
    kg_chunks: 设置graphRAG的返回的chunks
    rel_text_list: 设置graphRAG构建的一个关系的文本 : [电源] -> (供电) -> [小米设备]
    """

    messages: Annotated[list[BaseMessage], add_messages]
    query: str
    rewritten_query: str | None = None
    products: list[VectorProductSearchSchema] | None = None
    vectors_chunks: list[VectorChunkSearchSchema] | None = None
    hyde_chunks: list[VectorChunkSearchSchema] | None = None
    web_search_results: list[WebSearchChunkSchema] | None = None
    rrf_results: list[VectorChunkSearchSchema] | None = None
    kg_chunks: list[VectorChunkSearchSchema] | None = None
    rel_text_list: list[str] | None = None
    rerank_chunks: list[QueryRerankChunksSchema] | None = None
    # 后端自身的访问地址（如 http://127.0.0.1:8000/files/），
    # 用于把切片里的 MinIO 直链改写成走后端的图片代理
    media_base_url: str | None = None

    # 普通 bool：由串行节点（意图/产品/rrf/重排）写入，并行分支不要写它。
    # 不能用 or_ reducer：初始 True 会把后续的 False 抵消掉，失败永远停不下来；
    # 也不能用 and_：LangGraph 会先用类型默认值 False 归约输入，True 会被吃掉。
    should_continue: bool = True
    error: str | None = None


class QueryWriterSchema(BaseModel):
    error: str | None = None
    node: str
    status: Literal["success", "failed", "running"]


class QueryGraphContextSchema(BaseModel):
    # milvus_chunk_repo: VectorChunk
    # milvus_product_repo: VectorProduct
    # milvus_entity_repo: VectorEntity
    milvus_chunk_repo: Any
    milvus_product_repo: Any
    milvus_entity_repo: Any
    neo4j_repo: Any
    # model_config = ConfigDict(arbitrary_types_allowed=True)


class QuerySourceInfo(BaseModel):
    """回复来源标注"""

    # 如果是file，title就=file_name ，如果是web，此刻title就是web
    title: str
    url: str
    source: Literal["web", "file"]
