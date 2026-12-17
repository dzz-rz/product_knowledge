import asyncio
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

from agents.chain import ainvoke_llm_json
from bs4 import BeautifulSoup


@dataclass
class TableBlock:
    start: int  # 在原文中的起始偏移
    end: int  # 在原文中的结束偏移（不含）
    raw: str  # 原始表格文本（Markdown 块或 <table> 块）
    context: str  # 小节标题 + 前置说明
    kind: str  # "markdown" 或 "html"


class MarkdownTableRewriter:
    """
    把 Markdown / HTML 表格转写为自然语言描述。

    LLM 调用由外部封装好的 ``ainvoke_llm_json(prompt_name, kwargs)`` 完成，
    类本身不持有任何 LLM 配置或提示词模板。

    流程：
        1. 读取 Markdown 文件；
        2. 定位所有 Markdown 表格块与 HTML 表格块，并为每块收集上下文；
        3. 逐块调用 ``ainvoke_llm_json`` 转写为自然语言；
        4. 按原位置倒序替换（或追加）回原文；
        5. 写回文件。
    """

    MD_SEP_RE = re.compile(r"^\s*\|?(\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")
    MD_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
    MD_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*)$")

    def __init__(
        self,
        max_concurrency: int = 4,
        description_key: str = "description",
    ):
        """
        Args:
            prompt_name: 传给 ``ainvoke_llm_json`` 的提示词名称。
            max_concurrency: 同时转写的表格数上限。

            description_key: LLM 返回 JSON 中存放自然语言描述的字段名。
        """
        self.prompt_name = "table_natural_generate"
        self.max_concurrency = max_concurrency

        self.description_key = description_key

    # ------------------------------------------------------------------
    # 对外入口
    # ------------------------------------------------------------------
    async def rewrite_file(self, md_path: Path) -> Path:
        """
        读取 Markdown 文件，转写其中所有表格，写回原文件。

        Args:
            md_path: Markdown 文件路径。

        Returns:
            Path: 传入的路径（已原地修改）。
        """
        text = await asyncio.to_thread(md_path.read_text, encoding="utf-8")

        new_text = await self.rewrite_text(text)
        backup = md_path.with_suffix(".raw.md")
        await asyncio.to_thread(backup.write_text, text, encoding="utf-8")
        await asyncio.to_thread(md_path.write_text, new_text, encoding="utf-8")
        return md_path

    async def rewrite_text(self, text: str) -> str:
        """
        对一段文本中的所有表格做自然语言转写。

        Args:
            text: 原始 Markdown / HTML 混合文本。

        Returns:
            str: 转写后的文本。
        """
        blocks = self.find_all_tables(text)

        if not blocks:
            return text

        sem = asyncio.Semaphore(self.max_concurrency)

        async def _one(block: TableBlock) -> str:
            async with sem:
                return await self._rewrite_block(block)

        descriptions = await asyncio.gather(*(_one(b) for b in blocks))

        result = text
        for block, desc in sorted(
            zip(blocks, descriptions), key=lambda x: x[0].start, reverse=True
        ):
            if not desc:
                # 转写失败：保留原表格，不做替换
                continue
            result = result[: block.start] + desc + result[block.end :]
        return result

    # ------------------------------------------------------------------
    # 单表转写
    # ------------------------------------------------------------------
    async def _rewrite_block(self, block: TableBlock) -> str:
        """
        调用外部封装的 ``ainvoke_llm_json``，把单个表格块转写为自然语言。

        Args:
            block: 单个表格块。

        Returns:
            str: 自然语言描述。若 LLM 返回中缺少描述字段，返回空串，
                调用方在替换时会跳过（见 ``rewrite_text`` 的过滤逻辑）。
        """
        result = await ainvoke_llm_json(
            self.prompt_name,
            {
                "context": block.context or "（无上下文）",
                "table": block.raw,
            },
        )
        if not isinstance(result, dict):
            return ""
        desc = result.get(self.description_key, "")
        return desc.strip() if isinstance(desc, str) else ""

    # ------------------------------------------------------------------
    # 定位：Markdown 表格
    # ------------------------------------------------------------------
    def _find_markdown_tables(self, text: str) -> List[TableBlock]:
        lines = text.splitlines(keepends=True)
        offsets, acc = [], 0
        for ln in lines:
            offsets.append(acc)
            acc += len(ln)

        blocks: List[TableBlock] = []
        i, n = 0, len(lines)
        in_code = False
        while i < n:
            line = lines[i]
            if line.strip().startswith("```"):
                in_code = not in_code
                i += 1
                continue
            if in_code:
                i += 1
                continue

            if (
                self.MD_ROW_RE.match(line.rstrip("\n"))
                and i + 1 < n
                and self.MD_SEP_RE.match(lines[i + 1].rstrip("\n"))
            ):
                start_line = i
                j = i + 2
                while j < n and self.MD_ROW_RE.match(lines[j].rstrip("\n")):
                    j += 1
                start = offsets[start_line]
                end = offsets[j - 1] + len(lines[j - 1])
                raw = text[start:end]
                context = self._md_context(lines, start_line)
                blocks.append(TableBlock(start, end, raw, context, "markdown"))
                i = j
            else:
                i += 1
        return blocks

    def _md_context(self, lines, table_start_line: int, max_para: int = 2) -> str:
        heading = ""
        paras, buf = [], []
        for k in range(table_start_line - 1, -1, -1):
            s = lines[k].strip()
            if not s:
                if buf:
                    paras.insert(0, " ".join(buf))
                    buf = []
                if len(paras) >= max_para:
                    break
                continue
            m = self.MD_HEADING_RE.match(s)
            if m:
                heading = m.group(2).strip()
                break
            buf.insert(0, s)
        if buf:
            paras.insert(0, " ".join(buf))
        ctx = []
        if heading:
            ctx.append(f"小节：{heading}")
        if paras:
            ctx.append("前文：" + " ".join(paras[-max_para:]))
        return "\n".join(ctx)

    # ------------------------------------------------------------------
    # 定位：HTML 表格
    # ------------------------------------------------------------------
    def _find_html_tables(self, text: str) -> List[TableBlock]:
        soup = BeautifulSoup(text, "html.parser")
        blocks: List[TableBlock] = []
        for tbl in soup.find_all("table"):
            raw = str(tbl)
            start = text.find(raw)
            if start == -1:
                continue
            end = start + len(raw)
            ctx_parts = []
            cap = tbl.find("caption")
            if cap:
                ctx_parts.append(f"表格标题：{cap.get_text(strip=True)}")
            prev = tbl.find_previous(["h1", "h2", "h3", "h4", "h5", "h6"])
            if prev:
                ctx_parts.append(f"小节：{prev.get_text(strip=True)}")
            else:
                head_md = None
                for m in self.MD_HEADING_RE.finditer(text, 0, start):
                    head_md = m
                if head_md:
                    ctx_parts.append(f"小节：{head_md.group(2).strip()}")
            blocks.append(TableBlock(start, end, raw, "\n".join(ctx_parts), "html"))
        return blocks

    # ------------------------------------------------------------------
    # 合并 + 去重
    # ------------------------------------------------------------------
    def find_all_tables(self, text: str) -> List[TableBlock]:
        """
        定位文本中所有表格块（Markdown + HTML），按起始位置排序并去重。

        Returns:
            List[TableBlock]: 按 ``start`` 升序排列的表格块列表。
        """
        blocks = self._find_markdown_tables(text) + self._find_html_tables(text)
        blocks.sort(key=lambda b: b.start)

        deduped: List[TableBlock] = []
        for b in blocks:
            if deduped and b.start < deduped[-1].end:
                continue
            deduped.append(b)
        return deduped
