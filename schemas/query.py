from typing import Literal

from pydantic import BaseModel


class QueryGraphStateSchema(BaseModel):
    query: str
    should_continue: bool = True
    error: str | None = None


class QueryWriterSchema(BaseModel):
    error: str | None = None
    node: str
    status: Literal["success", "failed", "running"]
