# 把 LangGraph 节点执行过程中产生的不同状态，打包成前端能够识别的标准事件（Event）字典。

from typing import Any

from schemas.query import QuerySourceInfo, QueryWriterSchema


def step_event(step: QueryWriterSchema) -> dict[str, Any]:
    return {"type": "step", "data": step.model_dump()}


def answer_delta_event(delta: str) -> dict[str, Any]:
    return {"type": "answer_delta", "data": delta}


def source_url_event(sources: list[QuerySourceInfo]) -> dict[str, Any]:
    return {"type": "source", "data": [source.model_dump() for source in sources]}
