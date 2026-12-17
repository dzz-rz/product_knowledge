import json

from agents.chain import ainvoke_llm_json
from schemas.ingest import VectorProductSearchSchema
from schemas.neo4j import (
    MilvusEntitySearchSchema,
    Neo4jEntitiesLinkChunk,
    Neo4jEntity,
    Neo4jOneJumpNode,
    Neo4jWeightEntities,
)
from schemas.query import (
    QueryGraphStateSchema,
    QueryWriterSchema,
    QueryGraphContextSchema,
    VectorChunkSearchSchema,
)
from langgraph.config import get_stream_writer

from utils.embeddings import get_hybrid_embeddings_batch
from utils.log import log
from langgraph.runtime import Runtime

from workflows.query.stream_events import step_event


async def kg_search(
    state: QueryGraphStateSchema, runtime: Runtime[QueryGraphContextSchema]
):
    """neo4j搜索"""
    writer = get_stream_writer()
    writer(QueryWriterSchema(node="kg_search", status="running"))

    # 总思路.根据实体名称搜索对应的chunk_id  拿到chunk_id 从milvus中找到chunk
    query = state.rewritten_query
    milvus_chunk_repo = runtime.context.milvus_chunk_repo
    milvus_entity_repo = runtime.context.milvus_entity_repo
    milvus_product_repo = runtime.context.milvus_product_repo
    neo4j_repo = runtime.context.neo4j_repo
    log.info(f"state.products${state.products}")
    assert isinstance(state.products, list), "state.products is not list"
    products = [product.product_name for product in state.products]
    log.info(f"products${products}")
    # 1.要使用llm根据用户的提问提取entity
    try:
        entities_results = await ainvoke_llm_json(
            "query_generate_entity", {"query": query}
        )
        log.info(f"实体名称${entities_results}")
        if entities_results is None:
            log.error("kg_search 实体抽取返回 None")
            return {}
        entities: list[str] = entities_results.get("entities", [])
    except Exception as e:
        log.error(e)
        writer(
            step_event(
                QueryWriterSchema(error=str(e), node="kg_search", status="failed")
            )
        )
        # 并行分支不写 should_continue/error，失败时字段保持 None
        return {}
    try:
        # 2.把实体去milvus中找
        # 2.1. 稀疏稠密向量
        vectors = await get_hybrid_embeddings_batch(entities)
        dense_vectors = [vector.get("dense") for vector in vectors]
        sparse_vectors = [vector.get("sparse") for vector in vectors]

        # 2.3. 去milvus找对应的实体
        entities_list: list[MilvusEntitySearchSchema] = (
            await milvus_entity_repo.search_data(
                dense_vectors=dense_vectors,
                sparse_vectors=sparse_vectors,
                product_names=products,
            )
        )
    except Exception as e:
        log.error(e)
        writer(
            step_event(
                QueryWriterSchema(error=str(e), node="kg_search", status="failed")
            )
        )
        # 并行分支不写 should_continue/error，失败时字段保持 None
        return {}
    log.info(f"对应实体${entities_list}")
    # 3. 将milvus中提取出来的Entity，从neo4j中查找种子节点
    seed_nodes: list[Neo4jEntity] = []
    try:
        for entity in entities_list:
            node: Neo4jEntity | None = await neo4j_repo.search_nodes(
                entity.entity_name, entity.product_name
            )
            if node:
                seed_nodes.append(node)
    except Exception as e:
        log.error(f"获取种子节点失败,错误是 {str(e)}")
        writer(
            step_event(
                QueryWriterSchema(error=str(e), node="kg_search", status="failed")
            )
        )
        # 并行分支不写 should_continue/error，失败时字段保持 None
        return {}
    # 4. 利用种子节点，获取一跳节点（非种子节点）
    try:
        one_jump_nodes: list[Neo4jOneJumpNode] = await neo4j_repo.search_node_one_jump(
            entities=seed_nodes
        )
    except Exception as e:
        log.error(f"获取一跳节点失败,错误是 {str(e)}")
        writer(
            step_event(
                QueryWriterSchema(error=str(e), node="kg_search", status="failed")
            )
        )
        # 并行分支不写 should_continue/error，失败时字段保持 None
        return {}
    log.info(f"种子节点${seed_nodes}")
    log.info(f"一跳节点${one_jump_nodes}")
    # 5.给种子节点和非种子节点乘以一个权重，种子节点的权重更高，和种子节点关系的其他节点权重低
    # 把一跳节点的头尾拿出来设置权重，如果是种子节点权重高，一跳节点权重低
    weights: tuple[float, float] = (2.0, 1.0)
    node_weight_map: dict[tuple[str, str], float] = {}
    # {('entity_name','product_name'),权重} tuple里面的可以组成一个唯一标识
    # 5.1. 增加权重
    try:
        for seed_node in seed_nodes:
            key = (seed_node.product_name, seed_node.entity_name)
            if key not in node_weight_map:
                node_weight_map[key] = weights[0]

        for one_jump_node in one_jump_nodes:
            # 判断一跳的头和尾是不是种子节点
            head_key = (one_jump_node.product_name, one_jump_node.head_name)
            if head_key not in node_weight_map:
                # 一跳
                node_weight_map[key] = weights[1]
            tail_key = (one_jump_node.product_name, one_jump_node.tail_name)
            if tail_key not in node_weight_map:
                # 一跳
                node_weight_map[key] = weights[1]

        entities_weight: list[Neo4jWeightEntities] = [
            Neo4jWeightEntities(product_name=key[0], entity_name=key[1], weight=value)
            for key, value in node_weight_map.items()
        ]
        sorted_chunks: list[Neo4jEntitiesLinkChunk] = (
            await neo4j_repo.search_weight_entities_chunks(entities_weight)
        )
    except Exception as e:
        log.error(f"设置权重失败,错误是 {str(e)}")
        writer(
            step_event(
                QueryWriterSchema(error=str(e), node="kg_search", status="failed")
            )
        )
        # 并行分支不写 should_continue/error，失败时字段保持 None
        return {}

    # 6. 把chunk_ids拿到获取对应的chunk
    try:
        chunk_ids: list[str] = [chunk.chunk_id for chunk in sorted_chunks]
        kg_chunks: list[VectorChunkSearchSchema] = await milvus_chunk_repo.search_chunk(
            chunk_ids
        )

        # 7.为了方便大模型理解这些节点的关系，可以构建一个关系的文本 : [电源] -> (供电) -> [小米设备]
        rel_text_list: list[str] = []
        for rel in one_jump_nodes:
            val = f"[{rel.product_name}]{rel.head_name}(${rel.head_description})->(${rel.rel_type})->{rel.tail_name}(${rel.tail_description})"
            rel_text_list.append(val)
    except Exception as e:
        log.error(f"获取对应chunk失败,错误是 {str(e)}")
        writer(
            step_event(
                QueryWriterSchema(error=str(e), node="kg_search", status="failed")
            )
        )
        # 并行分支不写 should_continue/error，失败时字段保持 None
        return {}

    log.info(f"kg_chunks${kg_chunks}")
    log.info(f"rel_text_list${rel_text_list}")
    writer(step_event(QueryWriterSchema(node="kg_search", status="success")))
    return {
        "kg_chunks": kg_chunks,
        "rel_text_list": rel_text_list,
    }
