import asyncio
import logging
from typing import Optional
from dataclasses import dataclass

import dashscope
from dashscope import TextReRank
from asgiref.sync import sync_to_async

from schemas.query import QueryRerankChunksSchema
from conf import app_config

logger = logging.getLogger(__name__)


async def rerank_documents(
    query: str, chunks: list[QueryRerankChunksSchema]
) -> Optional[list[QueryRerankChunksSchema]]:
    """
    使用 Qwen 文本重排序模型对 chunks 进行异步重排序。
    注意：调用方在传入 chunks 前，需确保其 schema 中已定义 `rerank_score` 字段用于回填。
    """
    if not chunks:
        return []

    # 1. 构造文档列表：优先使用 content，没有则降级使用 snippet
    documents = []
    for chunk in chunks:
        text = chunk.content or chunk.snippet or ""
        # 如果你想把 title 等信息也拼进去帮助重排序，可以取消注释：
        # if chunk.title:
        #     text = f"标题：{chunk.title}\n内容：{text}"
        documents.append(text)

    # 2. 调用 DashScope 异步重排序 (使用 sync_to_async 包装同步 SDK)
    try:
        response = await sync_to_async(TextReRank.call)(
            model="qwen3-rerank",  # 可替换为 "qwen3.7-text-rerank"
            query=query,
            documents=documents,
            return_documents=True,
            api_key=app_config.bailian.api_key,
        )
    except Exception as e:
        logger.error(f"重排序 API 请求异常: {e}")
        return chunks  # 发生异常时降级：返回原始顺序

    # 3. 解析返回结果
    if response.status_code == 200:
        results = response.output.results
        reranked_chunks = []

        for res in results:
            idx = res.index
            score = res.relevance_score

            # 回填分数 (需确保 schema 中允许动态赋值或有该字段)
            try:
                chunks[idx].rerank_score = score
            except AttributeError:
                # 如果你的 schema 里没定义 rerank_score，可以用字典方式或忽略
                pass

            reranked_chunks.append(chunks[idx])

        # 按分数从高到低排序
        reranked_chunks.sort(
            key=lambda x: getattr(x, "rerank_score", 0.0), reverse=True
        )

        return reranked_chunks
    else:
        # 处理失败情况，打印日志，返回原始列表作为降级
        logger.error(f"重排序失败: {response.status_code}, {response.message}")
        return chunks
