from agents.chain import ainvoke_llm_str
from schemas.ingest import (
    IngestGraphContextSchema,
    IngestGraphStateSchema,
    IngestWriterSchema,
    VectorProductInsertSchema,
)
from utils.embeddings import get_hybrid_embeddings_batch
from langgraph.runtime import Runtime
from langgraph.config import get_stream_writer
from utils.log import log


async def chunk_extract_products(
    state: IngestGraphStateSchema, runtime: Runtime[IngestGraphContextSchema]
):
    """对chunk做产品识别"""
    writer = get_stream_writer()
    writer(IngestWriterSchema(node="chunk_extract_products", status="running"))
    # 1.先去写一个把传入的内容进行向量化的方法
    context = runtime.context
    # 产品识别,就是简单的给这个文章进行归总一下,然后向量化
    if state.md_chunks:
        top_chunks = state.md_chunks[:5]
    chunks_content = "\n\n".join(
        f"{chunk.title}\n{chunk.content}" for chunk in top_chunks
    )
    try:
        # 归总
        product_name = await ainvoke_llm_str(
            "recognize_product",
            {"file_name": state.file_path.name, "context": chunks_content},
        )
        vectors = await get_hybrid_embeddings_batch([product_name])

        # 2.再写一个 可以进行创建向量集合表且可以实现插入,搜索的类
        res = await context.milvus_product_repo.search_product(
            dense_vectors=[vectors[0]["dense"]],
            sparse_vectors=[vectors[0]["sparse"]],
        )
        log.info(f"产品识别{res}")
        if res and res[0][0]["distance"] < 0.95:
            # 插入
            await context.milvus_product_repo.insert_data(
                VectorProductInsertSchema(
                    file_url=state.file_url,
                    file_name=state.file_path.name,
                    product_name=product_name,
                    dense_vector=vectors[0]["dense"],
                    sparse_vector=vectors[0]["sparse"],
                )
            )
        log.info(product_name)
        writer(IngestWriterSchema(node="chunk_extract_products", status="running"))
        return {"should_continue": True, "product_name": product_name}
    except Exception as e:
        writer(
            IngestWriterSchema(
                node="chunk_extract_products", status="failed", error=str(e)
            )
        )
        return {"should_continue": False, "error": str(e)}
