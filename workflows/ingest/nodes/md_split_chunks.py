import json
from uuid import uuid4

from langchain_text_splitters import MarkdownHeaderTextSplitter
from langgraph.config import get_stream_writer
from markdown_chunker import MarkdownChunkingStrategy
from utils.log import log
from schemas.ingest import (
    IngestGraphStateSchema,
    IngestMdChunkSchema,
    IngestWriterSchema,
)
from agents.chain import ainvoke_llm_str


async def md_split_chunks(state: IngestGraphStateSchema):
    """md切块"""
    writer = get_stream_writer()
    writer(IngestWriterSchema(node="md_split_chunks", status="running"))
    assert state.md_content is not None, "state.md_chunks is None"
    md_content = state.md_content
    # 1.根据标题切块
    header_split_on = [
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
        ("####", "h4"),
        ("#####", "h5"),
        ("######", "h6"),
    ]
    try:
        header_spliter = MarkdownHeaderTextSplitter(header_split_on)

        header_chunks = header_spliter.split_text(md_content)

        # 再给内容进行切分，用markdown_chunker库进行 uv add markdown_chunker
        strategy = MarkdownChunkingStrategy(
            min_chunk_len=100, soft_max_len=300, hard_max_len=500
        )
        md_chunks = []
        # global_index = 0
        for header_chunk in header_chunks:
            # 标题
            if header_chunk.metadata:
                chunk_title = header_chunk.metadata
            else:
                resp = await ainvoke_llm_str(
                    "generate_chunk_title", {"content": header_chunk.page_content}
                )
                # log.info(resp)
                chunk_title = {"h1": resp}

            # 对象转为str
            title = json.dumps(chunk_title, ensure_ascii=False)
            # 内容
            new_content = header_chunk.page_content.replace("\r\n", "\n").replace(
                "\r", "\n"
            )
            chunks = strategy.chunk_markdown(new_content)
            for index, chunk in enumerate(chunks):
                # 标题，内容，文件名称，序号
                file = state.pdf_to_md_path
                assert file is not None, "pdf_to_md_path 不能为空"
                md_chunk = IngestMdChunkSchema(
                    title=title,
                    chunk_id=uuid4().hex,
                    file_name=file.name,
                    content=chunk,
                    file_url=state.file_url,
                    header_chunk_index=index,
                )
                md_chunks.append(md_chunk)
                # global_index += 1
        log.info(f"切片后：{md_chunks}")
        writer(IngestWriterSchema(node="md_split_chunks", status="success"))
        return {"md_chunks": md_chunks}
    except Exception as e:
        writer(
            IngestWriterSchema(node="md_split_chunks", status="failed", error=str(e))
        )
        return {"should_continue": False, "error": str(e)}
