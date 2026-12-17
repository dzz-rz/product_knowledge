from langgraph.graph import END, StateGraph

from clients.neo4j_client import neo4j_client
from clients.postgre_client import postgre_client
from clients.milvus_client import milvus_client
from extractors.product_extractor import VectorChunk, VectorEntity, VectorProduct
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from repositories.neo4j_repo import Neo4jRepositories
from schemas.query import QueryGraphStateSchema, QueryGraphContextSchema
from langchain_core.messages import HumanMessage

from .nodes.kg_search import kg_search
from .nodes.product_extract import product_extract
from .nodes.hyde_retrieve import hyde_retrieve
from .nodes.intent_recognize import intent_recognize
from .nodes.rerank import rerank
from .nodes.result_fusion import result_fusion
from .nodes.rrf_rank import rrf_rank
from .nodes.vector_retrieve import vector_retrieve
from .nodes.web_search import web_search
import asyncio
import sys

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def should_continue(state: QueryGraphStateSchema) -> str:
    """检查状态中的 should_continue 标志"""
    if state.should_continue:
        # 这里返回的字符串需要和 add_conditional_edges 的映射字典对应
        return "continue"
    else:
        return "end"


def fan_out_to_retrievers(state: QueryGraphStateSchema):
    """产品识别成功后并行进入 4 个检索节点；失败则直接结束，
    避免下游节点在 products/rewritten_query 为 None 时抛断言错误。"""
    if state.should_continue:
        return ["vector_retrieve", "hyde_retrieve", "web_search", "kg_search"]
    return END


def graph_builder():
    graph = StateGraph(
        state_schema=QueryGraphStateSchema, context_schema=QueryGraphContextSchema
    )
    graph.add_node(intent_recognize)  # 意图识别
    graph.add_node(product_extract)  # 产品识别
    graph.add_node(vector_retrieve)  # 向量检索
    graph.add_node(hyde_retrieve)  # hyde检索
    graph.add_node(web_search)  # 网络搜索
    graph.add_node(kg_search)
    graph.add_node(rrf_rank)  # rrf融合排序
    graph.add_node(rerank)  # 重排序
    graph.add_node(result_fusion)  # 结果融合

    graph.set_entry_point("intent_recognize")

    graph.add_conditional_edges(
        "intent_recognize", should_continue, {"continue": "product_extract", "end": END}
    )
    graph.add_conditional_edges("product_extract", fan_out_to_retrievers)
    graph.add_edge(
        ["vector_retrieve", "hyde_retrieve", "web_search", "kg_search"], "rrf_rank"
    )
    # graph.add_conditional_edges(
    #     "web_search", should_continue, {"continue": "rrf_rank", "end": END}
    # )
    graph.add_conditional_edges(
        "rrf_rank", should_continue, {"continue": "rerank", "end": END}
    )
    graph.add_conditional_edges(
        "rerank", should_continue, {"continue": "result_fusion", "end": END}
    )

    graph.add_edge("result_fusion", END)

    return graph


async def get_graph():
    builder = graph_builder()
    await postgre_client.startup()
    checkpointer = AsyncPostgresSaver(conn=postgre_client.pool)
    await checkpointer.setup()
    graph = builder.compile(checkpointer=checkpointer)
    return graph


async def main():
    await postgre_client.startup()
    graph = await get_graph()
    await milvus_client.startup()
    await neo4j_client.startup()
    assert milvus_client.client is not None, "milvus_client.client is None"
    assert neo4j_client.driver is not None, "neo4j_client.driver is None"
    context = QueryGraphContextSchema(
        milvus_product_repo=VectorProduct(milvus_client.client),
        milvus_chunk_repo=VectorChunk(milvus_client.client),
        milvus_entity_repo=VectorEntity(milvus_client.client),
        neo4j_repo=Neo4jRepositories(neo4j_client.driver),
    )
    query = "我打算用它来测直流电流，具体的接线和操作流程是怎样的？"
    async for chunk in graph.astream(
        input=QueryGraphStateSchema(
            query=query, messages=[HumanMessage(content=query)], should_continue=True
        ),
        context=context,  # type: ignore[arg-type]
        stream_mode="custom",
        config={"configurable": {"thread_id": "001"}},
    ):
        print(chunk)


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
