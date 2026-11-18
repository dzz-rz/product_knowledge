from pydantic import BaseModel, Field


class MilvusEntityInsertSchema(BaseModel):
    """传入milvus插入的"""

    chunk_id: int = Field(..., description="chunk对应的id")
    entity_name: str = Field(..., description="实体名称")
    product_name: str = Field(..., description="抽离出来的文件名称")
    dense_vector: list[float] | None = None
    sparse_vector: dict[int, float] | None = None


class MilvusEntitySearchSchema(BaseModel):
    """从milvus搜索时返回的"""

    id: int
    chunk_id: int = Field(..., description="chunk对应的id")
    entity_name: str = Field(..., description="实体名称")
    product_name: str
    distance: float
