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
    """向量检索：根据用户的问题，以及从产品识别中提取出来的相关产品，从向量数据库中检索出chunk块"""
    writer = get_stream_writer()
    writer(QueryWriterSchema(node="vector_retrieve", status="running"))
    context = runtime.context
    assert state.rewritten_query is not None, "state.rewritten_query is None"
    query = state.rewritten_query
    assert isinstance(state.products, list), "state.products is not list"
    products_names = [product.product_name for product in state.products]
    try:
        # 1.问题向量化
        vectors = await get_hybrid_embeddings_batch([query])
        dense_vectors = vectors[0].get("dense")
        sparse_vectors = vectors[0].get("sparse")
        chunks = await context.milvus_chunk_repo.search_data(
            products_names=products_names,
            dense_vectors=[dense_vectors],
            sparse_vectors=[sparse_vectors],
        )
        # log.info(chunks)
        writer(QueryWriterSchema(node="vector_retrieve", status="success"))
        return {"vectors_chunks": chunks}
    except Exception as e:
        # 并行分支不写 should_continue/error，避免同一超步多写冲突；
        # 失败时该字段保持 None，由 rrf_rank 统一判定并终止流程。
        log.error(f"vector_retrieve 失败: {e}")
        writer(QueryWriterSchema(node="vector_retrieve", status="failed", error=str(e)))
        return {}
