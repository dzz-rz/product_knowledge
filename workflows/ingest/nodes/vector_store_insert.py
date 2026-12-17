from schemas.ingest import (
    IngestGraphContextSchema,
    IngestGraphStateSchema,
    IngestMdChunkSchema,
    IngestWriterSchema,
)
from langgraph.runtime import Runtime

from utils.embeddings import get_hybrid_embeddings_batch
from utils.log import log
from langgraph.config import get_stream_writer


async def vector_store_insert(
    state: IngestGraphStateSchema, runtime: Runtime[IngestGraphContextSchema]
):
    """把chunk存向量库"""
    writer = get_stream_writer()
    writer(IngestWriterSchema(node="vector_store_insert", status="running"))
    # 把chunk内容进行向量化

    # 1.封装一个类进行创建chunk向量集合表
    assert state.md_chunks is not None, "state.md_chunks is None"
    md_chunks = state.md_chunks
    context = runtime.context

    contents: list[str] = [chunk.content for chunk in md_chunks]
    try:
        resp = await get_hybrid_embeddings_batch(contents)

        dense_vectors: list[list[float]] = [item["dense"] for item in resp]
        sparse_vectors: list[dict[int, float]] = [item["sparse"] for item in resp]
        # 切片里存的 file_name 是 md 文件名（如 airpods.pdf.md），
        # 用 pdf 文件名删除会匹配不到旧切片，重新入库后旧数据仍会留在库里
        assert state.pdf_to_md_path is not None, "pdf_to_md_path 不能为空"
        await context.milvus_chunk_repo.delete_data(state.pdf_to_md_path.name)
        # 传上去

        list_items: list[IngestMdChunkSchema] = []
        for chunks, dense_vector, sparse_vector in zip(
            md_chunks, dense_vectors, sparse_vectors
        ):
            list_items.append(
                IngestMdChunkSchema(
                    title=chunks.title,
                    file_name=chunks.file_name,
                    content=chunks.content,
                    chunk_id=chunks.chunk_id,
                    header_chunk_index=chunks.header_chunk_index,
                    product_name=state.product_name,
                    dense_vector=dense_vector,
                    sparse_vector=sparse_vector,
                    file_url=state.file_url,
                )
            )
        await context.milvus_chunk_repo.insert_data(list_items)
        writer(IngestWriterSchema(node="vector_store_insert", status="success"))
        return {"should_continue": True}
    except Exception as e:
        writer(
            IngestWriterSchema(
                node="vector_store_insert", status="failed", error=str(e)
            )
        )
        return {"should_continue": False, "error": str(e)}
