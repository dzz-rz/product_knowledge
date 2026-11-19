import asyncio
from importlib.util import source_from_cache

from schemas.neo4j import (
    ENTITY_TYPES,
    RELATIONSHIP_TYPES,
    MilvusEntityAddSchema,
    MilvusEntityInsertSchema,
    MilvusRelationAddSchema,
)
from utils.embeddings import get_hybrid_embeddings_batch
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
from utils.log import log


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
    assert state.product_name is not None, "state.product_name is None"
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
    extract_results: list[dict | None] = await asyncio.gather(*tasks)  # 多线程执行

    entities_count = 0
    rela_count = 0
    # 3.将提取到的entity，relation存储到neo4j中
    for result in extract_results:
        if result is None:
            continue
        nodes: list[dict] = result.get("nodes", [])
        rels: list[dict] = result.get("relationships", [])
        if not nodes or not rels:
            continue
        entities: list[MilvusEntityAddSchema] = []
        relations: list[MilvusRelationAddSchema] = []
        chunk_id = result["chunk_id"]
        for node in nodes:
            name = node.get("entity_name", "")
            type_ = node.get("entity_type", "")
            description = node.get("description", "")
            if type_ not in ENTITY_TYPES:
                continue
            if not name:
                continue
            entities.append(
                MilvusEntityAddSchema(
                    entity_name=name,
                    entity_type=type_,
                    description=description,
                    chunk_id=chunk_id,
                    product_name=state.product_name,
                )
            )
        unique_entity_names: list[str] = [entity.entity_name for entity in entities]
        for rel in rels:
            source = rel.get("source", "")
            target = rel.get("target", "")
            relationship = rel.get("relationship", "")
            # 如果source和target不在创建的实体中的话,就不append
            if source not in unique_entity_names or target not in unique_entity_names:
                continue
            if relationship not in RELATIONSHIP_TYPES:
                continue
            relations.append(
                MilvusRelationAddSchema(
                    product_name=state.product_name,
                    source=source,
                    target=target,
                    relationship=relationship,
                )
            )
        await neo4j_repo.add_nodes_relation(
            entities=entities,
            relations=relations,
            chunk_id=chunk_id,
            product_name=state.product_name,
        )
        # 4.将entity存储到milvus中
        milvus_entities_list: list[MilvusEntityInsertSchema] = []

        names = [entity.entity_name for entity in entities]
        vectors = await get_hybrid_embeddings_batch(names)
        for entity, vector in zip(entities, vectors):
            milvus_entities_list.append(
                MilvusEntityInsertSchema(
                    chunk_id=chunk_id,
                    entity_name=entity.entity_name,
                    product_name=state.product_name,
                    dense_vector=vector[0]["dense"],
                    sparse_vector=vector[0]["sparse"],
                )
            )

        await context.milvus_entity_repo.insert_collection(milvus_entities_list)
        entities_count += len(entities)
        rela_count += len(relations)
    log.info(
        f"知识图谱节点执行完成,插入的实体数量是:{entities_count},插入的关系数量 {rela_count}"
    )
