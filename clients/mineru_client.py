import asyncio
import re
import shutil
import zipfile
from pathlib import Path
from typing import Optional

import httpx
from conf import app_config
from utils.table_nature_language import MarkdownTableRewriter


class AsyncMinerUParser:
    """
    MinerU 精准解析 API 全异步封装（本地文件上传模式）。

    该类用于通过 MinerU 的精准解析 API 异步解析单个 PDF 文件，并自动将
    解析生成的 Markdown 文件（重命名为 ``{stem}.md``）以及图片目录（``images/``）
    下载并整理到指定的输出目录中。

    Attributes:
        BASE_URL (str): MinerU API 的基础请求地址。
        token (str): MinerU API Token（从配置中读取）。
        model_version (str): 使用的模型版本（``pipeline`` 或 ``vlm``）。
        headers (dict): HTTP 请求头，包含鉴权信息。
        timeout (float): httpx 单次请求的超时时间（秒）。
    """

    BASE_URL = app_config.mineru.base_url

    def __init__(
        self,
        model_version: str = "vlm",
        timeout: float = 60.0,
    ):
        """
        初始化解析器实例。

        Args:
            model_version (str, optional): MinerU 模型版本。可选 ``pipeline``
                或 ``vlm``，推荐使用 ``vlm``。默认为 ``"vlm"``。
            timeout (float, optional): httpx 单次请求的超时时间（秒）。
                默认为 ``60.0``。
        """
        self.token = app_config.mineru.token
        self.model_version = model_version
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.token}",
        }
        self.timeout = timeout

    # ------------------------------------------------------------------
    # 1. 申请上传链接
    # ------------------------------------------------------------------
    async def _request_upload_url(
        self, client: httpx.AsyncClient, file_name: str
    ) -> dict:
        """
        向 MinerU 申请文件上传链接及解析任务 ID。

        Args:
            client (httpx.AsyncClient): 共享的异步 HTTP 客户端。
            file_name (str): 待上传的文件名（含扩展名，如 ``"demo.pdf"``）。

        Returns:
            dict: 包含 ``batch_id``（批量任务 ID）和 ``file_urls``
                （上传链接列表）的字典。

        Raises:
            RuntimeError: 当接口返回的 ``code`` 不为 0 时抛出。
            httpx.HTTPStatusError: 当 HTTP 状态码非 2xx 时抛出。
        """
        url = f"{self.BASE_URL}/file-urls/batch"
        payload = {
            "files": [{"name": file_name}],
            "model_version": self.model_version,
        }
        resp = await client.post(url, headers=self.headers, json=payload)
        resp.raise_for_status()
        result = resp.json()
        if result.get("code") != 0:
            raise RuntimeError(f"申请上传链接失败: {result.get('msg')}")
        return result["data"]  # {batch_id, file_urls}

    # ------------------------------------------------------------------
    # 2. 上传文件（PUT 到 OSS）
    # ------------------------------------------------------------------
    async def _upload_file(
        self, client: httpx.AsyncClient, upload_url: str, file_path: Path
    ) -> None:
        """
        将本地文件 PUT 上传到 OSS 签名链接。

        该方法会一次性读取文件内容并上传。对于 200MB 以内的文件，
        同步读取的开销在可接受范围内。

        Args:
            client (httpx.AsyncClient): 共享的异步 HTTP 客户端。
            upload_url (str): OSS 签名上传 URL。
            file_path (Path): 本地待上传文件的路径。

        Raises:
            RuntimeError: 当 HTTP 状态码不是 200 或 201 时抛出。
        """
        with open(file_path, "rb") as f:
            content = f.read()
        resp = await client.put(upload_url, content=content)
        if resp.status_code not in (200, 201):
            raise RuntimeError(f"文件上传失败, HTTP {resp.status_code}")

    # ------------------------------------------------------------------
    # 3. 轮询批量结果
    # ------------------------------------------------------------------
    async def _poll_batch_result(
        self,
        client: httpx.AsyncClient,
        batch_id: str,
        timeout: int = 600,
        interval: int = 5,
    ) -> str:
        """
        轮询批量解析任务的结果，直到完成、失败或超时。

        Args:
            client (httpx.AsyncClient): 共享的异步 HTTP 客户端。
            batch_id (str): 批量任务 ID。
            timeout (int, optional): 轮询超时时间（秒）。默认为 ``600``。
            interval (int, optional): 每次轮询的间隔时间（秒）。默认为 ``5``。

        Returns:
            str: 解析完成后结果压缩包的下载地址（``full_zip_url``）。

        Raises:
            RuntimeError: 当接口返回错误或任务状态为 ``failed`` 时抛出。
            TimeoutError: 当轮询超过 ``timeout`` 仍未完成时抛出。
        """
        url = f"{self.BASE_URL}/extract-results/batch/{batch_id}"
        start = asyncio.get_event_loop().time()
        while asyncio.get_event_loop().time() - start < timeout:
            resp = await client.get(url, headers=self.headers)
            resp.raise_for_status()
            result = resp.json()
            if result.get("code") != 0:
                raise RuntimeError(f"查询任务失败: {result.get('msg')}")

            extract_results = result["data"].get("extract_result", [])
            if not extract_results:
                await asyncio.sleep(interval)
                continue

            item = extract_results[0]
            state = item.get("state")
            if state == "done":
                return item["full_zip_url"]
            elif state == "failed":
                raise RuntimeError(f"解析失败: {item.get('err_msg')}")
            # waiting-file / pending / running / converting → 继续轮询
            await asyncio.sleep(interval)

        raise TimeoutError(f"轮询超时（{timeout}s），batch_id: {batch_id}")

    async def _table_to_natural_language(self, md_path: Path) -> None:
        """
        把 Markdown 中的所有表格转写为自然语言并原地替换。

        Args:
            md_path: 已落地的 Markdown 文件路径。
        """
        rewriter = MarkdownTableRewriter(
            max_concurrency=4,
            description_key="description",
        )
        await rewriter.rewrite_file(md_path)

    # ------------------------------------------------------------------
    # 4. 下载并解压 Zip
    # ------------------------------------------------------------------
    async def _download_and_extract(
        self,
        client: httpx.AsyncClient,
        zip_url: str,
        output_dir: Path,
        stem: str,
    ) -> Path:
        """
        异步流式下载结果压缩包，并解压整理到指定输出目录。

        下载使用流式写入磁盘以控制内存占用；解压与文件移动属于纯
        CPU/磁盘操作，通过 ``asyncio.to_thread`` 放入线程池执行，
        避免阻塞事件循环。

        Args:
            client (httpx.AsyncClient): 共享的异步 HTTP 客户端。
            zip_url (str): 结果压缩包的下载地址。
            output_dir (Path): 输出目录。
            stem (str): 输出文件的主名称（通常为 PDF 文件名去掉后缀）。

        Returns:
            Path: 最终生成的 Markdown 文件的本地完整路径。

        Raises:
            FileNotFoundError: 压缩包内未找到 ``full.md`` 时抛出。
            httpx.HTTPStatusError: 下载请求失败时抛出。
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        tmp_zip = output_dir / f"{stem}.zip"

        # 异步流式下载
        async with client.stream("GET", zip_url) as r:
            r.raise_for_status()
            with open(tmp_zip, "wb") as f:
                async for chunk in r.aiter_bytes(chunk_size=8192):
                    f.write(chunk)

        # 解压 + 文件整理放到线程池，并返回最终 md 路径
        md_path = await asyncio.to_thread(
            self._extract_and_move, tmp_zip, output_dir, stem
        )
        await self._table_to_natural_language(md_path)
        return md_path

    def _extract_and_move(self, tmp_zip: Path, output_dir: Path, stem: str) -> Path:
        """
        同步解压结果压缩包，并将 ``full.md`` 与 ``images/`` 整理到输出目录。

        该方法设计为在线程池中执行（由 :meth:`_download_and_extract` 通过
        ``asyncio.to_thread`` 调用），内部为纯同步阻塞的磁盘操作。

        具体行为：
            1. 解压到临时目录 ``.tmp_{stem}``；
            2. 查找 ``full.md``，移动并重命名为 ``{stem}.md``；
            3. 若存在 ``images/`` 目录，整体移动到 ``output_dir/images``；
            4. 清理临时目录与临时 zip 文件。

        Args:
            tmp_zip (Path): 已下载的压缩包路径。
            output_dir (Path): 最终输出目录。
            stem (str): 输出文件主名称。

        Returns:
            Path: 最终生成的 Markdown 文件的本地完整路径。

        Raises:
            FileNotFoundError: 压缩包内未找到 ``full.md`` 时抛出。
            zipfile.BadZipFile: 压缩包损坏时抛出。
        """
        tmp_extract = output_dir / f".tmp_{stem}"
        if tmp_extract.exists():
            shutil.rmtree(tmp_extract)

        with zipfile.ZipFile(tmp_zip, "r") as zf:
            zf.extractall(tmp_extract)

        md_files = list(tmp_extract.rglob("full.md"))
        if not md_files:
            shutil.rmtree(tmp_extract, ignore_errors=True)
            tmp_zip.unlink(missing_ok=True)
            raise FileNotFoundError("解析结果中未找到 full.md")

        src_md = md_files[0]
        src_root = src_md.parent

        # 移动 md 并重命名
        dst_md = output_dir / f"{stem}.md"
        shutil.move(str(src_md), str(dst_md))

        # 移动 images
        src_images = src_root / "images"
        dst_images = output_dir / "images"
        if src_images.exists() and src_images.is_dir():
            if dst_images.exists():
                shutil.rmtree(dst_images)
            shutil.move(str(src_images), str(dst_images))

        # 清理
        shutil.rmtree(tmp_extract, ignore_errors=True)
        tmp_zip.unlink(missing_ok=True)

        return dst_md
