import math
import asyncio


def _normalize_sync(sparse_dict: dict[int, float]) -> dict[int, float]:
    """同步的归一化逻辑，专门处理 dict"""
    if not sparse_dict:
        return {}

    # 提取所有的 float 值
    values = list(sparse_dict.values())

    # 计算 L2 范数
    l2_norm = math.sqrt(sum(v**2 for v in values))

    # 防止除以 0
    if l2_norm == 0:
        return sparse_dict

    # 归一化并保留原来的 key
    return {k: v / l2_norm for k, v in sparse_dict.items()}


async def normalize_sparse_dict_async(
    sparse_dict: dict[int, float],
) -> dict[int, float]:
    """
    异步包装器，使用 asyncio.to_thread 防止阻塞事件循环
    """
    if not sparse_dict:
        return {}
    # 把同步计算放进线程池执行
    return await asyncio.to_thread(_normalize_sync, sparse_dict)
