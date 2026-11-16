from typing import Annotated, Any, Literal

from langgraph.graph import add_messages
from pydantic import BaseModel
from langchain_core.messages import BaseMessage


class QueryGraphStateSchema(BaseModel):
    """
    rewritten_query:实体识别后正规化的问题
    entities:实体识别后的返回的实体
    """

    messages: Annotated[list[BaseMessage], add_messages]
    query: str
    rewritten_query: str | None = None
    entities: list[str] | None = None
    should_continue: bool = True
    error: str | None = None


class QueryWriterSchema(BaseModel):
    error: str | None = None
    node: str
    status: Literal["success", "failed", "running"]


class QueryGraphContextSchema(BaseModel):
    milvus_chunk_repo: Any
    milvus_entity_repo: Any
