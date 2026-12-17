import asyncio
import hashlib
import hmac
import mimetypes
from pathlib import Path
from datetime import datetime, timezone
from typing import List, Optional
from urllib.parse import quote
from conf import app_config
import httpx


class PureHTTPMinioClient:
    """
    纯 HTTP 实现的异步 MinIO 客户端
    包含：AWS V4 签名、内容哈希去重、异步并发。
    """

    def __init__(
        self,
        endpoint: str = app_config.minio.endpoint,
        access_key: str = app_config.minio.access_key,
        secret_key: str = app_config.minio.secret_key,
        bucket_name: str = app_config.minio.bucket_name,
        region: str = "us-east-1",
        timeout: float = 60.0,
    ):
        if not endpoint.startswith(("http://", "https://")):
            endpoint = f"http://{endpoint}"

        self.endpoint = endpoint.rstrip("/")
        self.access_key = access_key
        self.secret_key = secret_key
        self.bucket_name = bucket_name
        self.region = region
        self.timeout = timeout

        self._client: Optional[httpx.AsyncClient] = None
        self._bucket_checked = False

    async def _get_client(self) -> httpx.AsyncClient:
        """懒加载获取全局复用的 AsyncClient"""
        if self._client is None or self._client.is_closed:
            # 显式禁用压缩，防止 httpx 自动加 Accept-Encoding
            self._client = httpx.AsyncClient(
                timeout=self.timeout, headers={"Accept-Encoding": "identity"}
            )
        return self._client

    async def close(self):
        """应用关闭时调用，释放连接池"""
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    def _sign(
        self, method: str, url_path: str, headers: dict, payload_hash: str
    ) -> dict:
        now = datetime.now(timezone.utc)
        amz_date = now.strftime("%Y%m%dT%H%M%SZ")
        date_stamp = now.strftime("%Y%m%d")

        # 1. 整理 Host (必须带端口)
        parsed = httpx.URL(self.endpoint)
        host = parsed.host
        if parsed.port and parsed.port not in (80, 443):
            host = f"{host}:{parsed.port}"

        # 2. 强制加入签名头 (与 httpx 最终发出的保持一致)
        headers["Host"] = host
        headers["x-amz-date"] = amz_date
        headers["x-amz-content-sha256"] = payload_hash
        headers["Accept"] = "*/*"
        headers["Accept-Encoding"] = "identity"
        headers["User-Agent"] = "python-httpx/0.27.0"

        # 必须保证 Content-Type 参与签名
        if "Content-Type" not in headers:
            headers["Content-Type"] = "application/octet-stream"

        # 3. 构造 Canonical Request
        # 注意：AWS 要求头部键全小写，按字母排序，值去除前后空格
        lower_headers = {k.lower(): v.strip() for k, v in headers.items()}
        signed_headers = ";".join(sorted(lower_headers.keys()))
        canonical_headers = "".join(
            f"{k}:{lower_headers[k]}\n" for k in sorted(lower_headers.keys())
        )

        # 对路径进行 URL 编码（S3 规范要求）
        encoded_path = quote(url_path, safe="/")

        canonical_request = f"{method}\n{encoded_path}\n\n{canonical_headers}\n{signed_headers}\n{payload_hash}"

        # 4. 构造 String to Sign
        algorithm = "AWS4-HMAC-SHA256"
        credential_scope = f"{date_stamp}/{self.region}/s3/aws4_request"
        string_to_sign = (
            f"{algorithm}\n{amz_date}\n{credential_scope}\n"
            f"{hashlib.sha256(canonical_request.encode('utf-8')).hexdigest()}"
        )

        # 5. 计算签名
        def sign(key, msg):
            return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()

        k_date = sign(f"AWS4{self.secret_key}".encode("utf-8"), date_stamp)
        k_region = sign(k_date, self.region)
        k_service = sign(k_region, "s3")
        k_signing = sign(k_service, "aws4_request")

        signature = hmac.new(
            k_signing, string_to_sign.encode("utf-8"), hashlib.sha256
        ).hexdigest()

        # 6. 组装 Authorization Header
        headers["Authorization"] = (
            f"{algorithm} Credential={self.access_key}/{credential_scope}, "
            f"SignedHeaders={signed_headers}, Signature={signature}"
        )

        return headers

    def _calc_sha256_empty(self) -> str:
        return hashlib.sha256(b"").hexdigest()

    async def check_bucket(self) -> None:
        """检查并创建 Bucket，利用 _bucket_checked 避免并发重复请求"""
        if self._bucket_checked:
            return

        client = await self._get_client()
        url_path = f"/{self.bucket_name}"
        payload_hash = self._calc_sha256_empty()

        headers = self._sign("HEAD", url_path, {}, payload_hash)
        resp = await client.head(f"{self.endpoint}{url_path}", headers=headers)

        if resp.status_code == 404:
            headers = self._sign("PUT", url_path, {}, payload_hash)
            resp = await client.put(f"{self.endpoint}{url_path}", headers=headers)

            # 👈 修复：忽略 409 Conflict（因为并发时别人可能已经建好了）
            if resp.status_code not in (200, 409):
                resp.raise_for_status()

            if resp.status_code == 200:
                print(f"✅ 已创建 Bucket: {self.bucket_name}")

        self._bucket_checked = True

    async def upload_file(
        self, file_path: Path, file_name: Optional[str] = None
    ) -> str:
        file_path = Path(file_path)
        if not file_path.is_file():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        # 未显式指定 object_name（如文档图片上传）时，退回使用文件名
        object_name = file_name or file_path.name
        url_path = f"/{self.bucket_name}/{object_name}"

        client = await self._get_client()
        await self.check_bucket()

        # 检查文件是否已存在
        check_headers = self._sign("HEAD", url_path, {}, self._calc_sha256_empty())
        resp = await client.head(f"{self.endpoint}{url_path}", headers=check_headers)

        if resp.status_code == 200:
            print(f"⏭️ 文件已存在，跳过上传: {object_name}")
            return f"{self.endpoint}/{self.bucket_name}/{object_name}"

        with open(file_path, "rb") as f:
            content = f.read()

        payload_hash = hashlib.sha256(content).hexdigest()

        # 按后缀写入正确的 Content-Type，浏览器才能把图片当成图片渲染
        content_type = (
            mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
        )

        # 显式加入 Content-Length 并签名
        headers_to_sign = {
            "Content-Length": str(len(content)),
            "Content-Type": content_type,
        }

        upload_headers = self._sign(
            "PUT",
            url_path,
            headers_to_sign,
            payload_hash,
        )

        # 发送 PUT 请求
        resp = await client.put(
            f"{self.endpoint}{url_path}",
            content=content,
            headers=upload_headers,
        )

        if resp.status_code not in (200, 201):
            raise RuntimeError(f"上传失败: {resp.status_code} - {resp.text}")

        print(f"✅ 上传成功: {file_path.name} -> {object_name}")
        return f"{self.endpoint}/{self.bucket_name}/{object_name}"

    async def upload_files(self, file_paths: List[Path]) -> List[str]:
        """并发批量上传"""
        tasks = [self.upload_file(path) for path in file_paths]
        return await asyncio.gather(*tasks)

    async def download_file(self, object_name: str) -> tuple[bytes, str]:
        """读取 MinIO 对象，返回 (内容, Content-Type)。

        浏览器无法携带 MinIO 签名，桶保持私有，图片统一走后端代理。
        """
        url_path = f"/{self.bucket_name}/{quote(object_name, safe='/')}"
        client = await self._get_client()
        headers = self._sign("GET", url_path, {}, self._calc_sha256_empty())
        resp = await client.get(f"{self.endpoint}{url_path}", headers=headers)

        if resp.status_code == 404:
            raise FileNotFoundError(f"对象不存在: {object_name}")
        if resp.status_code != 200:
            raise RuntimeError(f"读取失败: {resp.status_code} - {resp.text}")

        media_type = resp.headers.get("Content-Type", "application/octet-stream")
        # 历史对象上传时统一用了 octet-stream，按后缀兜底，保证浏览器能渲染
        if media_type == "application/octet-stream":
            media_type = mimetypes.guess_type(object_name)[0] or media_type
        return resp.content, media_type
