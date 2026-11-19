from pydantic import BaseModel, Field


class MilvusEntityInsertSchema(BaseModel):
    """传入milvus插入的"""

    chunk_id: int = Field(..., description="chunk对应的id")
    entity_name: str = Field(..., description="实体名称")
    product_name: str = Field(..., description="抽离出来的文件名称")
    dense_vector: list[float]
    sparse_vector: dict[int, float]


class MilvusEntitySearchSchema(BaseModel):
    """从milvus搜索时返回的"""

    id: int
    chunk_id: int = Field(..., description="chunk对应的id")
    entity_name: str = Field(..., description="实体名称")
    product_name: str
    distance: float


# 实体类型集合

ENTITY_TYPES = set(
    {
        "Product",
        "Brand",
        "Feature",
        "Component",
        "Operation",
        "Specification",
        "App",
        "Indicator",
        "Problem/Error",
    }
)

# 关系类型集合（包含系统自动生成的 Chunk 提及关系）
RELATIONSHIP_TYPES = {
    # --- 大模型提取的业务关系 ---
    "BELONGS_TO",
    "HAS_FEATURE",
    "HAS_COMPONENT",
    "HAS_SPEC",
    "CONTROLLED_BY",
    "REQUIRES",
    "SUPPORTS_APP",
    "INDICATES",
    "TROUBLESHOOTING",
    # --- 系统自动建立的文本块与实体的关系 ---
    "MENTIONS",  # Chunk -> Entity 提及关系
}


class MilvusEntityAddSchema(BaseModel):
    """add实体
    实体名称，实体类型，实体描述，所处的chunk_id
    """

    product_name: str
    entity_name: str
    entity_type: str
    description: str | None = None
    chunk_id: str = Field(..., description="实体所在的chunk_id")


class MilvusRelationAddSchema(BaseModel):
    """add关系"""

    product_name: str
    source: str = Field(..., description="关系起点的节点")
    target: str = Field(..., description="关系终点的节点")
    relationship: str = Field(..., description="关系描述")
