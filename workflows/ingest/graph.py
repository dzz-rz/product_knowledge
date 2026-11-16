from pathlib import Path

from langgraph.graph import END, StateGraph

from clients.milvus_client import MilvusManager
from extractors.entity_extractor import VectorEntity, VectorChunk
from schemas.ingest import IngestGraphContextSchema, IngestGraphStateSchema


from .nodes.chunk_extract_entities import chunk_extract_entities
from .nodes.md_convert_pdf import md_convert_pdf
from .nodes.md_process_images import md_process_images
from .nodes.md_split_chunks import md_split_chunks
from .nodes.minio_upload_pdf import minio_upload_pdf
from .nodes.vector_store_insert import vector_store_insert


def should_continue(state: IngestGraphStateSchema) -> str:
    """检查状态中的 should_continue 标志"""
    if state.should_continue:
        # 这里返回的字符串需要和 add_conditional_edges 的映射字典对应
        return "continue"
    else:
        return "end"


def builder():
    graph = StateGraph(state_schema=IngestGraphStateSchema)
    graph.add_node("upload_pdf", minio_upload_pdf)
    graph.add_node("convert_pdf", md_convert_pdf)
    graph.add_node("process_images", md_process_images)
    graph.add_node("split_chunks", md_split_chunks)
    graph.add_node("extract_entities", chunk_extract_entities)
    graph.add_node("store_vectors", vector_store_insert)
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
        "split_chunks", should_continue, {"continue": "extract_entities", "end": END}
    )

    graph.add_conditional_edges(
        "extract_entities", should_continue, {"continue": "store_vectors", "end": END}
    )
    graph.add_edge("store_vectors", END)

    return graph


async def main():
    graph = builder()
    app = graph.compile()
    textPdf = Path(__file__).parents[2] / "shubiao.pdf"
    md_dir = Path(__file__).parents[2] / "md_down"
    milvus_client = MilvusManager()
    await milvus_client.startup()
    context = IngestGraphContextSchema(
        milvus_entity_repo=VectorEntity(client=milvus_client.client),
        milvus_chunk_repo=VectorChunk(client=milvus_client.client),
    )
    await context.milvus_entity_repo.drop_collection()
    await context.milvus_entity_repo.create_collection()
    await context.milvus_chunk_repo.drop_collection()
    await context.milvus_chunk_repo.create_collection()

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
