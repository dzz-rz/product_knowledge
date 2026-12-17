from pathlib import Path

from langgraph.graph import END, StateGraph

from clients.neo4j_client import neo4j_client
from clients.milvus_client import milvus_client
from extractors.product_extractor import VectorEntity, VectorProduct, VectorChunk
from repositories.neo4j_repo import Neo4jRepositories
from schemas.ingest import (
    IngestGraphContextSchema,
    IngestGraphStateSchema,
    IngestWriterSchema,
)
from langgraph.config import get_stream_writer

from .nodes.chunk_extract_products import chunk_extract_products
from .nodes.md_convert_pdf import md_convert_pdf
from .nodes.md_process_images import md_process_images
from .nodes.md_split_chunks import md_split_chunks
from .nodes.minio_upload_pdf import minio_upload_pdf
from .nodes.vector_store_insert import vector_store_insert
from .nodes.kg_ingest import kg_ingest


def should_continue(state: IngestGraphStateSchema) -> str:
    """检查状态中的 should_continue 标志"""
    if state.should_continue:
        # 这里返回的字符串需要和 add_conditional_edges 的映射字典对应
        return "continue"
    else:
        return "end"


async def parallel_start(state: IngestGraphStateSchema):
    """使用桥接节点"""
    writer = get_stream_writer()
    writer(IngestWriterSchema(node="parallel_start", status="success"))
    return {
        "should_continue": True,
    }


def builder():
    graph = StateGraph(
        state_schema=IngestGraphStateSchema, context_schema=IngestGraphContextSchema
    )
    graph.add_node("upload_pdf", minio_upload_pdf)
    graph.add_node("convert_pdf", md_convert_pdf)
    graph.add_node("process_images", md_process_images)
    graph.add_node("split_chunks", md_split_chunks)
    graph.add_node("extract_products", chunk_extract_products)
    graph.add_node("store_vectors", vector_store_insert)
    graph.add_node("kg_ingest", kg_ingest)
    graph.add_node("parallel_start", parallel_start)
    graph.set_entry_point("upload_pdf")

    graph.add_conditional_edges(
        "upload_pdf", should_continue, {"continue": "convert_pdf", "end": END}
    )

    graph.add_conditional_edges(
        "convert_pdf", should_continue, {"continue": "process_images", "end": END}
    )

    graph.add_conditional_edges(
        "process_images", should_continue, {"continue": "split_chunks", "end": END}
    )

    graph.add_conditional_edges(
        "split_chunks", should_continue, {"continue": "extract_products", "end": END}
    )

    graph.add_conditional_edges(
        "extract_products", should_continue, {"continue": "parallel_start", "end": END}
    )
    graph.add_edge("parallel_start", "store_vectors")
    graph.add_edge("parallel_start", "kg_ingest")
    graph.add_edge(["store_vectors", "kg_ingest"], END)

    return graph


async def main():
    graph = builder()
    app = graph.compile()
    textPdf = Path(__file__).parents[2] / "shubiao.pdf"
    md_dir = Path(__file__).parents[2] / "md_down"

    await milvus_client.startup()
    await neo4j_client.startup()
    assert milvus_client.client is not None, "milvus_client.client is None"
    assert neo4j_client.driver is not None, "neo4j_client.driver is None"
    context = IngestGraphContextSchema(
        milvus_product_repo=VectorProduct(client=milvus_client.client),
        milvus_chunk_repo=VectorChunk(client=milvus_client.client),
        milvus_entity_repo=VectorEntity(client=milvus_client.client),
        neo4j_repo=Neo4jRepositories(neo4j_client.driver),
    )
    await context.milvus_product_repo.drop_collection()
    await context.milvus_product_repo.create_collection()
    await context.milvus_chunk_repo.drop_collection()
    await context.milvus_chunk_repo.create_collection()
    await context.milvus_entity_repo.drop_collection()
    await context.milvus_entity_repo.create_collection()
    async for chunk in app.astream(
        IngestGraphStateSchema(
            file_path=textPdf, md_dir=md_dir, file_url="http://www.baidu.com"
        ),
        context=context,
        stream_mode="custom",
    ):
        print(chunk)


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
