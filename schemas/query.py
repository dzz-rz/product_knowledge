from typing import Annotated, Any, Literal, Optional
from uuid import UUID

from langgraph.graph import add_messages
from pydantic import BaseModel
from langchain_core.messages import BaseMessage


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
    header_chunk_index: int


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
    """

    messages: Annotated[list[BaseMessage], add_messages]
    query: str
    rewritten_query: str | None = None
    products: list[dict[str, Any]] | None = None
    vectors_chunks: list[VectorChunkSearchSchema] | None = None
    hyde_chunks: list[VectorChunkSearchSchema] | None = None
    web_search_results: list[WebSearchChunkSchema] | None = None
    rrf_results: list[VectorChunkSearchSchema] | None = None
    rerank_chunks: list[QueryRerankChunksSchema] | None = None
    should_continue: bool = True
    error: str | None = None


class QueryWriterSchema(BaseModel):
    error: str | None = None
    node: str
    status: Literal["success", "failed", "running"]


class QueryGraphContextSchema(BaseModel):
    milvus_chunk_repo: Any
    milvus_product_repo: Any


class QuerySourceInfo(BaseModel):
    """回复来源标注"""

    # 如果是file，title就=file_name ，如果是web，此刻title就是web
    title: str
    url: str
    source: Literal["web", "file"]
