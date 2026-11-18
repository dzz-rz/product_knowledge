import json
from utils.embeddings import get_hybrid_embeddings_batch
from utils.log import log
from agents.chain import ainvoke_llm_json
from schemas.query import (
    QueryGraphContextSchema,
    QueryGraphStateSchema,
    QueryWriterSchema,
)
from langgraph.config import get_stream_writer
from langgraph.runtime import Runtime


async def product_extract(
    state: QueryGraphStateSchema, runtime: Runtime[QueryGraphContextSchema]
):
    """产品识别,从query中抽取关键产品,且从向量库中找到对应的产品"""
    writer = get_stream_writer()
    writer(QueryWriterSchema(node="product_extract", status="running"))
    context = runtime.context
    try:
        resp = await ainvoke_llm_json(
            "product_extract_prompt", {"messages": state.messages, "query": state.query}
        )
        log.info(resp)
        # json变为对象 loads / 对象变json用 dumps
        # data_dict = json.loads(resp)
        # log.info(f"实体化的{resp.get("normalized_query", "")}")
        normalized_query = resp.get("normalized_query", state.query)
        products = resp.get("product", "")
        # 从向量数据库中查找对应的产品
        resp = await get_hybrid_embeddings_batch([products])
        dense_vector = resp[0].get("dense")
        sparse_vector = resp[0].get("sparse")
        product_items = await context.milvus_product_repo.search_product(
            dense_vectors=[dense_vector], sparse_vectors=[sparse_vector]
        )
        # for item in product_items:
        log.info(normalized_query)
        writer(QueryWriterSchema(node="product_extract", status="success"))
        return {
            "should_continue": True,
            "rewritten_query": normalized_query,
            "products": product_items,
        }
    except Exception as e:
        writer(QueryWriterSchema(node="product_extract", status="failed", error=str(e)))
        return {"should_continue": False, "error": str(e)}
