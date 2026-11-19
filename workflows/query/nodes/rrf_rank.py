from schemas.query import (
    QueryGraphStateSchema,
    QueryWriterSchema,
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
    if state.vectors_chunks is not None and state.hyde_chunks is not None:
        all_chunks = state.vectors_chunks + state.hyde_chunks
    elif state.vectors_chunks is not None:
        all_chunks = state.vectors_chunks
    elif state.hyde_chunks is not None:
        all_chunks = state.hyde_chunks
    # 用字典按ID去重
    k = 60
    weights = (1.0, 1.0)
    unique_chunks = {}
    try:
        for chunk in all_chunks:
            if chunk.id not in unique_chunks:
                unique_chunks[chunk.id] = {
                    "chunk": chunk,
                    "score": 1 / (k + chunk.distance) * weights[0],
                }
            else:
                unique_chunks[chunk.id]["score"] += (
                    1 / (k + chunk.distance) * weights[1]
                )
        # 把字典里面的值转回列表
        chunks_list = list(unique_chunks.values())
        # 直接按照distance从大到小排序
        chunks_list.sort(key=lambda x: x["score"])
        chunks = [item["chunk"] for item in chunks_list][:10]
        writer(QueryWriterSchema(node="rrf_rank", status="success"))
        return {"should_continue": True, "rrf_results": chunks}
    except Exception as e:
        writer(QueryWriterSchema(node="rrf_rank", status="failed", error=str(e)))
        return {"should_continue": False, "error": str(e)}
