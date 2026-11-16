import asyncio
import dashscope


async def get_hybrid_embeddings_batch(texts: list[str], batch_size=10):
    """
    批量获取文本的混合向量（稠密 + 稀疏）。

    调用 DashScope 的 TextEmbedding 接口，将一批文本切分为多个小批次逐个请求，
    每个批次失败时最多重试 3 次（指数退避），全部成功后返回与输入文本一一对应的
    向量列表。

    参数:
        texts (list[str]): 待向量化的文本列表，每个元素对应一条文本。
        batch_size (int): 单次请求的最大文本条数，默认 10。
            DashScope 的 text-embedding 模型单次请求有文本条数上限，
            超过上限会返回错误，因此需要分批。

    返回:
        list[dict]: 与输入 `texts` 顺序一致的结果列表，每个元素为:
            {
                "dense": list[float],        # 稠密向量
                "sparse": dict[int, float],  # 稀疏向量，key 为维度索引，value 为权重
            }
            若某条文本没有稀疏向量，则 "sparse" 为空字典 {}。

    异常:
        Exception: 某一批次在重试 3 次后仍失败时，抛出最后一次捕获的异常，
            或抛出 RuntimeError 并附带 DashScope 返回的 code 和 message。
    """
    all_results = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]

        # 临时调试：确认每批数量和最大长度
        # print(f"batch {i//batch_size}: count={len(batch_texts)}, max_len={max(len(t) for t in batch_texts)}")

        last_error = None
        for attempt in range(3):  # 最多重试 3 次
            try:
                resp = await asyncio.to_thread(
                    dashscope.TextEmbedding.call,
                    model="qwen3.7-text-embedding",
                    input=batch_texts,
                    output_type="dense&sparse",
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
            dense = embedding_data["embedding"]
            sparse_raw = embedding_data.get("sparse_embedding", [])
            sparse_dict = {item["index"]: item["value"] for item in sparse_raw}
            all_results.append({"dense": dense, "sparse": sparse_dict})

    return all_results
