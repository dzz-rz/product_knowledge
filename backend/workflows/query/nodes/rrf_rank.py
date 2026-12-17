from schemas.query import (
    QueryGraphStateSchema,
    QueryWriterSchema,
    VectorChunkSearchSchema,
)
from langgraph.config import get_stream_writer
from utils.log import log


async def rrf_rank(state: QueryGraphStateSchema):
    """rrf融合排序：把hyde检索和向量搜索的答案进行融合重排，利用rrf算法
    核心思想：只看每个元素在各个列表中的排名位置，然后利用一个公式把这些排名综合起来，形成一个统一的排名
    公式： 1 / (60+在A结果的排名) + 1 / (60 + 在B结果的排名) = 最终的rrf得分
    """
    writer = get_stream_writer()
    writer(QueryWriterSchema(node="rrf_rank", status="running"))

    vectors_chunks = state.vectors_chunks
    hyde_chunks = state.hyde_chunks
    kg_chunks = state.kg_chunks

    # 并行检索节点失败时对应字段保持 None，这里统一判定并终止流程
    missing = [
        name
        for name, value in (
            ("vectors_chunks", vectors_chunks),
            ("hyde_chunks", hyde_chunks),
            ("kg_chunks", kg_chunks),
        )
        if value is None
    ]
    if missing:
        message = f"检索结果缺失: {', '.join(missing)}"
        log.error(message)
        writer(QueryWriterSchema(node="rrf_rank", status="failed", error=message))
        return {"should_continue": False, "error": message}
    # 用字典按ID去重
    k = 60
    weights = (1.0, 1.0, 1.0)
    try:
        # 对原始chunk进行排序，这样index 就是排名
        vectors_chunks.sort(key=lambda chunk: chunk.distance, reverse=True)
        hyde_chunks.sort(key=lambda chunk: chunk.distance, reverse=True)
        kg_chunks.sort(key=lambda chunk: chunk.distance, reverse=True)
        rrf_chunks: dict[int, tuple[VectorChunkSearchSchema, float]] = {}
        # 计算每个chunk的rrf_score
        for index, vector_chunk in enumerate(vectors_chunks, start=1):
            rrf_score = 1 / (k + index) * weights[0]
            rrf_chunks[vector_chunk.id] = (vector_chunk, rrf_score)

        for index, hyde_chunk in enumerate(hyde_chunks, start=1):
            rrf_score = 1 / (k + index) * weights[1]
            # 判断这个文档之前有没有被其他检索方式找到过？
            # 如果找到过，就把现在的分数加进去，如果没有就创建一条新的记录存起来
            if hyde_chunk.id in rrf_chunks:
                existing_score = rrf_chunks[hyde_chunk.id][1]
                current_score = rrf_score + existing_score
                rrf_chunks[hyde_chunk.id] = (hyde_chunk, current_score)
            else:
                rrf_chunks[hyde_chunk.id] = (hyde_chunk, rrf_score)

        for index, kg_chunk in enumerate(kg_chunks, start=1):
            rrf_score = 1 / (k + index) * weights[2]
            if kg_chunk.id in rrf_chunks:
                existing_score = rrf_chunks[kg_chunk.id][1]
                current_score = rrf_score + existing_score
                rrf_chunks[kg_chunk.id] = (kg_chunk, current_score)
            else:
                rrf_chunks[kg_chunk.id] = (kg_chunk, rrf_score)

        # chunks = [chunk for chunk,_in sorted(rrf_chunks.values(),key=lambda item:item[1],reverse=True)][:10]
        sorted_chunks = sorted(
            rrf_chunks.values(), key=lambda item: item[1], reverse=True
        )[:10]
        rrf_results = [chunk for chunk, _ in sorted_chunks]
        writer(QueryWriterSchema(node="rrf_rank", status="success"))
        return {"should_continue": True, "rrf_results": rrf_results}
    except Exception as e:
        writer(QueryWriterSchema(node="rrf_rank", status="failed", error=str(e)))
        return {"should_continue": False, "error": str(e)}
