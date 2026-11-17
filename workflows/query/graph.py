from langgraph.graph import END, StateGraph

from clients import postgre_client
from clients import milvus_client
from clients.milvus_client import MilvusManager
from extractors.entity_extractor import VectorChunk, VectorEntity
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from schemas.query import QueryGraphStateSchema, QueryGraphContextSchema
from langchain_core.messages import HumanMessage
from .nodes.entity_extract import entity_extract
from .nodes.hyde_retrieve import hyde_retrieve
from .nodes.intent_recognize import intent_recognize
from .nodes.rerank import rerank
from .nodes.result_fusion import result_fusion
from .nodes.rrf_rank import rrf_rank
from .nodes.vector_retrieve import vector_retrieve
from .nodes.web_search import web_search


def should_continue(state: QueryGraphStateSchema) -> str:
    """检查状态中的 should_continue 标志"""
    if state.should_continue:
        # 这里返回的字符串需要和 add_conditional_edges 的映射字典对应
        return "continue"
    else:
        return "end"


def graph_builder():
    graph = StateGraph(state_schema=QueryGraphStateSchema)
    graph.add_node(intent_recognize)  # 意图识别
    graph.add_node(entity_extract)  # 实体识别
    graph.add_node(vector_retrieve)  # 向量检索
    graph.add_node(hyde_retrieve)  # hyde检索
    graph.add_node(web_search)  # 网络搜索
    graph.add_node(rrf_rank)  # rrf融合排序
    graph.add_node(rerank)  # 重排序
    graph.add_node(result_fusion)  # 结果融合

    graph.set_entry_point("intent_recognize")

    graph.add_conditional_edges(
        "intent_recognize", should_continue, {"continue": "entity_extract", "end": END}
    )
    graph.add_conditional_edges(
        "entity_extract", should_continue, {"continue": "vector_retrieve", "end": END}
    )
    graph.add_conditional_edges(
        "vector_retrieve", should_continue, {"continue": "hyde_retrieve", "end": END}
    )
    graph.add_conditional_edges(
        "hyde_retrieve", should_continue, {"continue": "web_search", "end": END}
    )
    graph.add_conditional_edges(
        "web_search", should_continue, {"continue": "rrf_rank", "end": END}
    )
    graph.add_conditional_edges(
        "rrf_rank", should_continue, {"continue": "rerank", "end": END}
    )
    graph.add_conditional_edges(
        "rerank", should_continue, {"continue": "result_fusion", "end": END}
    )

    graph.add_edge("result_fusion", END)

    return graph


async def get_graph():
    graph_builder = graph_builder()
    checkpointer = AsyncPostgresSaver(conn=postgre_client.pool)
    await checkpointer.setup()
    graph = graph_builder.compile(checkpointer=checkpointer)
    return graph


async def main():
    await postgre_client.startup()
    graph = await get_graph()

    context = QueryGraphContextSchema(
        milvus_entity_repo=VectorEntity(milvus_client.client),
        milvus_chunk_repo=VectorChunk(milvus_client.client),
    )
    query = "如何安装电池"
    async for chunk in graph.astream(
        input=QueryGraphStateSchema(
            query=query, messages=[HumanMessage(content=query)]
        ),
        context=context,
        stream_mode="custom",
        config={"configurable": {"thread_id": "001"}},
    ):
        print(chunk)


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
