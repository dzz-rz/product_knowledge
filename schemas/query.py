from typing import Annotated, Literal

from langgraph.graph import add_messages
from pydantic import BaseModel
from langchain_core.messages import BaseMessage


class QueryGraphStateSchema(BaseModel):
    messages: Annotated[list[BaseMessage], add_messages]
    query: str
    should_continue: bool = True
    error: str | None = None


class QueryWriterSchema(BaseModel):
    error: str | None = None
    node: str
    status: Literal["success", "failed", "running"]
