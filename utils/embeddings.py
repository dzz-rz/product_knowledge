import asyncio
import dashscope


async def get_hybrid_embeddings_batch(texts, batch_size=10):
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
