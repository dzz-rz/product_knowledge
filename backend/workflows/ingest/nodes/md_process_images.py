import asyncio
import base64
from pathlib import Path
import re
from agents.prompts import load_prompt
from utils.log import log
import aiofiles
from langgraph.config import get_stream_writer
from schemas.ingest import IngestGraphStateSchema, IngestWriterSchema
from langchain_core.messages import HumanMessage
from agents.llms import vlm_client
from clients.minio_client import PureHTTPMinioClient

minio_client = PureHTTPMinioClient()


async def set_img_to_base64(img: Path) -> str:
    """读取图片并返回带 Data URI 前缀的 Base64 字符串"""
    async with aiofiles.open(img, "rb") as f:
        content = await f.read()
        # 先编码为 base64 字符串
        base64_str = base64.b64encode(content).decode("utf-8")

    # 根据图片后缀动态设置 MIME 类型（防止 png 被当成 jpeg 报错）
    suffix = img.suffix.lower()
    if suffix in [".jpg", ".jpeg"]:
        mime_type = "image/jpeg"
    elif suffix == ".png":
        mime_type = "image/png"
    elif suffix == ".webp":
        mime_type = "image/webp"
    elif suffix == ".gif":
        mime_type = "image/gif"
    else:
        mime_type = "image/jpeg"  # 默认 fallback

    # 返回完整的数据 URI 格式
    return f"data:{mime_type};base64,{base64_str}"


async def md_process_images(state: IngestGraphStateSchema):
    """处理md图片
    ![](images/d0bb29b167ac478ce5d46f7e02863386acdcf1ab9619430c75fef8ee95229a0a.jpg)
    1.把图片上传minio 获得url，替换md中的 () 里面的值
    2.把图片和上下文传给大模型，让大模型返回图解，填充到 [] 中
    """
    writer = get_stream_writer()
    writer(IngestWriterSchema(node="md_process_images", status="running"))
    new_path_dir = state.md_dir / "new_md.md"
    if new_path_dir.exists():
        log.info("检测到 new_md.md 已存在，跳过图片处理，直接读取文件...")
        try:
            async with aiofiles.open(new_path_dir, mode="r", encoding="utf-8") as f:
                cached_md_content = await f.read()
            writer(IngestWriterSchema(node="md_process_images", status="success"))
            return {"md_content": cached_md_content}  # 把内容原封不动传给下一个节点
        except Exception as e:
            log.error(f"读取缓存 md 文件失败: {e}")
            # 如果读取失败，就继续往下走，重新处理
    if state.pdf_to_md_path is None:
        writer(
            IngestWriterSchema(
                node="md_process_images", status="failed", error="无要操作的md文件"
            )
        )
        return {"should_continue": False, "error": "无要操作的md文件"}

    try:
        async with aiofiles.open(state.pdf_to_md_path, mode="r", encoding="utf-8") as f:
            md_content = await f.read()

        # 1.拿到所在的位置
        pattern = r"!\[(.*?)\]\(images/([^)]+)\)"
        matches = [match for match in re.finditer(pattern, md_content)]
        base_dir = state.pdf_to_md_path.parent / "images"
        if not base_dir.exists():
            return
        content_length = 100
        prompt = await load_prompt("image_to_description")
        for match in matches:
            # log.info(f"0:{match.group(0)}") ![](images/b44261313d1c0cd5d8f4762e0d8ad37c70e31657bced842f270aac34cbb2bc97.jpg)
            # log.info(f"1:{match.group(1)}") ''
            # log.info(f"2:{match.group(2)}") b44261313d1c0cd5d8f4762e0d8ad37c70e31657bced842f270aac34cbb2bc97.jpg

            start_pos = match.start()
            end_pos = match.end()
            pre_pos = start_pos - content_length
            next_pos = end_pos + content_length

            pre_content = md_content[max(0, pre_pos) : start_pos]
            next_content = md_content[end_pos:next_pos]
            # 把图片转为base64
            img_path = base_dir / match.group(2)
            if not img_path.is_file():
                continue

            base64_img = await set_img_to_base64(img_path)
            # 给大模型得出图解

            prompt_template = prompt.format(
                pre_text=pre_content, next_text=next_content
            )

            messages = [
                HumanMessage(
                    content=[
                        {"type": "text", "text": prompt_template},
                        {"type": "image_url", "image_url": {"url": base64_img}},
                    ]
                )
            ]
            results = await vlm_client.ainvoke(messages)
            description = results.content
            if isinstance(description, str):
                description = description.replace("\n", "").strip()
            elif isinstance(description, list):
                text_parts = []
                for item in description:
                    if isinstance(item, str):
                        text_parts.append(item)
                    elif isinstance(item, dict) and "text" in item:
                        text_parts.append(item["text"])
                    # 如果需要处理其他类型，可以继续加分支
                description = "".join(text_parts).replace("\n", "").strip()
            else:
                # 兜底：强制转成字符串
                description = str(description).replace("\n", "").strip()
            access_url = await minio_client.upload_file(img_path)
            new_text = f"![{description}]({access_url})"
            # 回填
            md_content = re.sub(pattern, new_text, md_content, count=1)

        writer(IngestWriterSchema(node="md_process_images", status="success"))
        return {"md_content": md_content}
    except Exception as e:
        writer(
            IngestWriterSchema(node="md_process_images", status="failed", error=str(e))
        )
        return {"should_continue": False, "error": str(e)}
