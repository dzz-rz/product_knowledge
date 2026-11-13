import dashscope
from dataclasses import dataclass
from typing import Optional

# 2. 异步调用函数（使用 asyncio.to_thread 避免阻塞事件循环）
import asyncio


async def get_hybrid_embedding(text: str):
    """
    调用 qwen3.7-text-embedding-flash 同时获取稠密和稀疏向量。
    """
    # 注意：DashScope SDK 的 TextEmbedding.call 是同步的
    # 我们在异步环境中用 to_thread 包装它
    resp = await asyncio.to_thread(
        dashscope.TextEmbedding.call,
        model="qwen3.7-text-embedding-flash",
        input=text,
        output_type="dense&sparse",  # 关键参数：要求同时返回两种向量
    )

    if resp.status_code != 200:
        raise RuntimeError(f"Embedding API 调用失败: {resp.code} - {resp.message}")

    # 解析响应
    # 根据 DashScope 标准响应结构，embeddings 是一个列表，对应输入的文本
    embedding_data = resp.output["embeddings"][0]

    # 提取稠密向量
    dense = embedding_data["embedding"]

    # 提取稀疏向量
    # 注意：API 可能返回 list[dict] 或类似结构，需要转换成你需要的 dict[int, float]
    sparse_raw = embedding_data.get("sparse_embedding", [])
    sparse_dict = {item["index"]: item["value"] for item in sparse_raw}

    return {"dense": dense, "sparse": sparse_dict}
