import json

from agents.chain import ainvoke_llm_json
from schemas.query import (
    QueryGraphContextSchema,
    QueryGraphStateSchema,
    QueryWriterSchema,
)
from langgraph.config import get_stream_writer
from utils.embeddings import get_hybrid_embeddings_batch
from utils.log import log
from langgraph.runtime import Runtime


async def hyde_retrieve(
    state: QueryGraphStateSchema, runtime: Runtime[QueryGraphContextSchema]
):
    """hyde检索：先让大模型生成一段假设性的答案，然后把这个放到向量中检索"""
    writer = get_stream_writer()
    writer(QueryWriterSchema(node="hyde_retrieve", status="running"))

    query = state.rewritten_query
    assert state.products is not None, "state.products is None"
    products = [product.product_name for product in state.products]
    context = runtime.context
    try:
        results = await ainvoke_llm_json("hyde_retrieve_prompt", {"query": query})

        # log.info(results)
        vectors = await get_hybrid_embeddings_batch([results["hypothetical_answer"]])
        dense_vector = vectors[0].get("dense", "")
        sparse_vector = vectors[0].get("sparse", "")
        hyde_chunks = await context.milvus_chunk_repo.search_data(
            products_names=products,
            dense_vectors=[dense_vector],
            sparse_vectors=[sparse_vector],
        )
        writer(QueryWriterSchema(node="hyde_retrieve", status="success"))
        return {"hyde_chunks": hyde_chunks}
    except Exception as e:
        # 并行分支不写 should_continue/error，失败时字段保持 None
        log.error(f"hyde_retrieve 失败: {e}")
        writer(QueryWriterSchema(node="hyde_retrieve", status="failed", error=str(e)))
        return {}
