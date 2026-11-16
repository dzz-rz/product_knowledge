from schemas.query import (
    QueryGraphStateSchema,
    QueryWriterSchema,
    QueryGraphContextSchema,
)
from langgraph.config import get_stream_writer

from utils.embeddings import get_hybrid_embeddings_batch
from utils.log import log
from langgraph.runtime import Runtime


async def vector_retrieve(
    state: QueryGraphStateSchema, runtime: Runtime[QueryGraphContextSchema]
):
    """向量检索：根据用户的问题，以及从实体识别中提取出来的相关实体，从向量数据库中检索出chunk块"""
    writer = get_stream_writer()
    writer(QueryWriterSchema(node="vector_retrieve", status="running"))
    context = runtime.context
    # try:
    #     # 1.实体向量化

    #     # [{},{}]
    #     # log.info(resp)

    #     log.info(entity_items)
    #     writer(QueryWriterSchema(node="vector_retrieve", status="failed", error=str(e)))
    #     return {"should_continue": False, "error": str(e)}
    # except Exception as e:
    #     writer(QueryWriterSchema(node="vector_retrieve", status="failed", error=str(e)))
    #     return {"should_continue": False, "error": str(e)}
