from schemas.query import (
    QueryGraphStateSchema,
    QueryRerankChunksSchema,
    QueryWriterSchema,
)
from langgraph.config import get_stream_writer

from utils.log import log
from utils.rerank import rerank_documents


async def rerank(state: QueryGraphStateSchema):
    """重排序：把rrf融合排序后的和网络搜索的再利用大模型的重排序模型进行重排"""
    writer = get_stream_writer()
    writer(QueryWriterSchema(node="rerank", status="running"))
    assert state.rrf_results is not None, "state.rrf_results is None"
    rrf_chunks = state.rrf_results
    assert state.web_search_results is not None, "state.web_search_results is None"
    web_chunks = state.web_search_results
    all_chunks: list[QueryRerankChunksSchema] = []
    for chunk in rrf_chunks:
        all_chunks.append(
            QueryRerankChunksSchema(
                distance=chunk.distance,
                title=chunk.title,
                file_url=chunk.file_url,
                file_name=chunk.file_name,
                product_name=chunk.product_name,
                content=chunk.content,
                header_chunk_index=chunk.header_chunk_index,
                source="embedding",
            )
        )
    for chunk in web_chunks:
        all_chunks.append(
            QueryRerankChunksSchema(
                snippet=chunk.snippet,
                url=chunk.url,
                source="web",
            )
        )

    try:
        assert state.rewritten_query is not None, "state.rewritten_query is None"
        resp = await rerank_documents(query=state.rewritten_query, chunks=all_chunks)
    except Exception as e:
        writer(QueryWriterSchema(node="rerank", status="failed", error=str(e)))
        return {"should_continue": False, "error": str(e)}

    # 取topK ，结合固定上下限+断崖式阈值判断，避免机械取前N条，保留语义相关的连续文档集合
    # 绝对差 和 相对比例
    max_length = 10
    min_length = 1
    # (a-b)
    max_gap_abs = 0.5
    # (a-b)/a
    max_ratio = 0.25
    k = 0
    if resp is not None:
        for index in range(0, len(resp) - 1):

            current_index = resp[index]
            next_index = resp[index + 1]
            if (
                current_index.rerank_score is not None
                and next_index.rerank_score is not None
            ):
                gap_abs = current_index.rerank_score - next_index.rerank_score
            else:
                gap_abs = 0.0
            if current_index.rerank_score is not None:
                gap_ratio = gap_abs / (current_index.rerank_score + 1e-6)  # 避免非常小
            else:
                gap_ratio = 0.0
            if gap_abs > max_gap_abs:
                break
            elif gap_ratio > max_ratio:
                break
            else:
                k += 1

        final_chunks = resp[0 : min(max(k, min_length), max_length)]
    # log.info(final_chunks)
    writer(QueryWriterSchema(node="rerank", status="success"))
    return {"should_continue": True, "rerank_chunks": final_chunks}
