import asyncio
import base64
from pathlib import Path
import re
from agents import load_prompt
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


async def read_content(md_path: Path):
    async with aiofiles.open(md_path, mode="r", encoding="utf-8") as f:
        return await f.read()


async def _gen_description(
    img_path: Path, pre_content: str, next_content: str, prompt_template
):
    """并发处理大模型生成图解
    因为minio这个没有放服务器，不是可以公网访问的url，那么就用base64的
    """
    base_img = await set_img_to_base64(img_path)

    prompt_template = prompt_template.format(
        pre_text=pre_content, next_text=next_content
    )

    messages = [
        HumanMessage(
            content=[
                {"type": "text", "text": prompt_template},
                {"type": "image_url", "image_url": {"url": base_img}},
            ]
        )
    ]
    results = await vlm_client.ainvoke(messages)
    # log.info(results.content)
    description = results.content
    return description.replace("\n", "").strip()


async def _upload(img_path: Path):
    """并发处理上传img"""
    return await minio_client.upload_file(img_path)


async def md_process_images(state: IngestGraphStateSchema):
    """处理md图片
    ![](images/d0bb29b167ac478ce5d46f7e02863386acdcf1ab9619430c75fef8ee95229a0a.jpg)
    1.把图片上传minio 获得url，替换md中的 () 里面的值
    2.把图片和上下文传给大模型，让大模型返回图解，填充到 [] 中
    """
    writer = get_stream_writer()
    writer(IngestWriterSchema(node="md_process_images", status="running"))

    if state.pdf_to_md_path is None:
        writer(
            IngestWriterSchema(
                node="md_process_images", status="failed", error="无要操作的md文件"
            )
        )
        return {"should_continue": False, "error": "无要操作的md文件"}

    md_content = await read_content(state.pdf_to_md_path)

    # 1.拿到所在的位置
    pattern = r"!\[(.*?)\]\(images/([^)]+)\)"
    matches = [match for match in re.finditer(pattern, md_content)]
    base_dir = state.pdf_to_md_path.parent / "images"
    if not base_dir.exists():
        return

    prepared = []
    content_length = 100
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
        prepared.append(
            {
                "start": start_pos,
                "end": end_pos,
                "pre_content": pre_content,
                "next_content": next_content,
                "img_path": img_path,
            }
            # {
            #     # match.group(0),
            #     start_pos,
            #     next_pos,
            #     img_path,
            #     pre_content,
            #     next_content,
            # }
        )
        # base_img = await set_img_to_base64(img_path)

        # 给大模型得出图解
        # prompt = await load_prompt("image_to_description")
        # prompt_template = prompt.format(pre_text=pre_content, next_text=next_content)

        # messages = [
        #     HumanMessage(
        #         content=[
        #             {"type": "text", "text": prompt_template},
        #             {"type": "image_url", "image_url": {"url": base_img}},
        #         ]
        #     )
        # ]
        # results = await vlm_client.ainvoke(messages)
        # # log.info(results.content)
        # description = results.content
        # description = description.replace("\n", "").strip()
        # access_url = await minio_client.upload_file(img_path)

        # images_list.append(
        #     {
        #         "start": start_pos,
        #         "end": end_pos,
        #         "url": access_url,
        #         "description": description,
        #     }
        # )
        # images_list.append((match.group(0), f"![{description}]({access_url})"))
    prompt = await load_prompt("image_to_description")
    descriptions = await asyncio.gather(
        *[
            _gen_description(
                img_path=li["img_path"],
                pre_content=li["pre_content"],
                next_content=li["next_content"],
                prompt_template=prompt,
            )
            for li in prepared
        ]
    )
    urls = await asyncio.gather(*[_upload(img_path=li["img_path"]) for li in prepared])
    # 回填 , 从后往前填
    paried = list(zip(prepared, descriptions, urls))

    paried.sort(key=lambda x: x[0]["start"], reverse=True)
    for li, description, access_url in paried:
        start = li["start"]
        end = li["end"]
        new_text = f"![{description}]({access_url})"
        md_content = md_content[:start] + new_text + md_content[end:]
    # for old_text,img,pre,nxt in prepared:
    #     start = item["start"]
    #     end = item["end"]
    #     url = item["url"]
    #     description = item["description"]
    #     new_text = f"![{description}]({url})"
    #     md_content = md_content[:start] + new_text + md_content[end:]

    # images_list = []
    # # 或者 根据group(0) ,因为这个是唯一的
    # for (old_text, _img, _pre, _next), description, access_url in zip(
    #     prepared, descriptions, urls
    # ):
    #     images_list.append((old_text, f"![{description}]({access_url})"))
    # for old_text, new_text in images_list:
    #     md_content = md_content.replace(old_text, new_text)

    new_path_dir = state.md_dir / "new_md.md"
    async with aiofiles.open(new_path_dir, mode="w", encoding="utf-8") as f:
        await f.write(md_content)
