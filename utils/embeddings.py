import asyncio
import dashscope


async def get_hybrid_embeddings_batch(
    texts: list[str],
    batch_size: int = 10,
    output_type: str = "dense&sparse",
):
    """
    批量获取文本的向量（支持稠密、稀疏、混合三种输出）。

    调用 DashScope 的 TextEmbedding 接口，将一批文本切分为多个小批次逐个请求，
    每个批次失败时最多重试 3 次（指数退避），全部成功后返回与输入文本一一对应的
    结果列表。

    参数:
        texts (list[str]): 待向量化的文本列表，每个元素对应一条文本。
        batch_size (int): 单次请求的最大文本条数，默认 10。
            DashScope 的 text-embedding 模型单次请求有文本条数上限，
            超过上限会返回错误，因此需要分批。
        output_type (str): 输出向量类型，可选：
            - "dense"          : 仅稠密向量
            - "sparse"         : 仅稀疏向量
            - "dense&sparse"   : 稠密 + 稀疏（默认，保持原有行为）

    返回:
        list[dict]: 与输入 `texts` 顺序一致的结果列表，每个元素根据 output_type 为:
            - "dense"        : {"dense": list[float]}
            - "sparse"       : {"sparse": dict[int, float]}
            - "dense&sparse" : {"dense": list[float], "sparse": dict[int, float]}
            若某条文本没有稀疏向量，则 "sparse" 为空字典 {}。

    异常:
        Exception: 某一批次在重试 3 次后仍失败时，抛出最后一次捕获的异常，
            或抛出 RuntimeError 并附带 DashScope 返回的 code 和 message。
    """
    if output_type not in ("dense", "sparse", "dense&sparse"):
        raise ValueError(
            f"output_type 必须为 'dense'、'sparse' 或 'dense&sparse'，收到: {output_type}"
        )

    all_results = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]

        last_error = None
        for attempt in range(3):  # 最多重试 3 次
            try:
                resp = await asyncio.to_thread(
                    dashscope.TextEmbedding.call,
                    model="qwen3.7-text-embedding",
                    input=batch_texts,
                    output_type=output_type,
                )
                if resp.status_code == 200:
                    break
                last_error = resp
            except Exception as e:
                last_error = e

            await asyncio.sleep(2**attempt)  # 退避等待
        else:
            # 三次都失败
            if isinstance(last_error, Exception):
                raise last_error
            raise RuntimeError(
                f"Embedding 重试后仍失败: {last_error.code} - {last_error.message}"
            )

        for embedding_data in resp.output["embeddings"]:
            item = {}
            if output_type in ("dense", "dense&sparse"):
                item["dense"] = embedding_data["embedding"]
            if output_type in ("sparse", "dense&sparse"):
                sparse_raw = embedding_data.get("sparse_embedding", [])
                item["sparse"] = {s["index"]: s["value"] for s in sparse_raw}
            all_results.append(item)

    return all_results


async def get_dense_embeddings_batch(texts: list[str], batch_size: int = 10):
    """仅获取稠密向量，返回 list[{"dense": list[float]}]。"""
    return await get_hybrid_embeddings_batch(
        texts, batch_size=batch_size, output_type="dense"
    )


async def get_sparse_embeddings_batch(texts: list[str], batch_size: int = 10):
    """仅获取稀疏向量，返回 list[{"sparse": dict[int, float]}]。"""
    return await get_hybrid_embeddings_batch(
        texts, batch_size=batch_size, output_type="sparse"
    )
