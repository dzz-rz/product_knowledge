import asyncio

from utils.log import log

from agents.chain import ainvoke_llm_json
from clients.neo4j_client import neo4j_client
from repositories.neo4j_repo import Neo4jRepositories
from schemas.ingest import (
    IngestGraphContextSchema,
    IngestGraphStateSchema,
    IngestMdChunkSchema,
    IngestWriterSchema,
)
from langgraph.config import get_stream_writer
from langgraph.runtime import Runtime


async def kg_ingest(
    state: IngestGraphStateSchema, runtime: Runtime[IngestGraphContextSchema]
):
    """添加知识图谱节点"""
    writer = get_stream_writer()
    writer(IngestWriterSchema(node="kg_ingest", status="running"))
    await neo4j_client.startup()
    assert neo4j_client.driver is not None, "neo4j_client.driver is  None,"
    neo4j_repo = Neo4jRepositories(neo4j_client.driver)
    # 1.将识别到产品的entity从neo4j和 milvus中删除 , 防止数据重复
    context = runtime.context
    await context.milvus_entity_repo.delete_entities_by_product(state.product_name)
    await neo4j_repo.delete_all()

    # 2.调用大模型，针对每一个markdownchunk提取entity和relation
    semapore = asyncio.Semaphore(5)

    async def generate_single(chunk: IngestMdChunkSchema):
        """并发多线程，需要设置并发量"""
        async with semapore:
            try:
                result = await ainvoke_llm_json("kg_generate", {"chunk": chunk.content})
                result["chunk_id"] = chunk.chunk_id
                if (
                    result.get("nodes", None) is None
                    or result.get("relationships", None) is None
                ):
                    return None
                return result
            except Exception as e:
                log.error(f"{chunk.chunk_id}生成实体和关系失败？！ 错误信息{str(e)}")
                return None

    assert state.md_chunks is not None, "state.md_chunks is None"
    tasks = [generate_single(chunk) for chunk in state.md_chunks]
    asyncio.gather(*tasks)  # 多线程执行

    # 3.将提取到的entity，relation存储到neo4j中

    # 4.将entity存储到milvus中
