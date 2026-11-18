from pymilvus import AsyncMilvusClient
from utils.log import log

from typing import Dict, Any


class MilvusManager:
    """Milvus 客户端与业务类的统一管理器

    client 是连接对象的持久化存放点，否则，建好的连接无处安放，无法复用，无法关闭
    （所有操作都复用同一个client对象，所以必须找一个地方存起来，反复取用）
    """

    def __init__(self):
        # 默认兜底配置
        self.config = {
            "host": "localhost",
            "port": 19530,
            "user": "",
            "password": "",
        }
        self.client: AsyncMilvusClient | None = None

    async def startup(self):
        """启动时初始化：连接 Milvus 并实例化业务类"""
        if self.client is not None:
            return

        host = self.config.get("host", "localhost")
        port = self.config.get("port", 19530)
        user = self.config.get("user", "")
        password = self.config.get("password", "")

        # 1. 拼接标准的 Milvus 连接地址
        uri = f"http://{host}:{port}"

        # 2. 拼接 Token 格式 (官方要求: user:password)
        # 如果 user 为空，说明可能没开鉴权，就不传 token
        token = f"{user}:{password}" if user else ""

        log.info(f"正在连接 Milvus: {uri}")

        # 3. 初始化异步客户端
        self.client = AsyncMilvusClient(uri=uri, token=token)

        log.info("Milvus 初始化完成")

    async def shutdown(self):
        """关闭时释放资源"""
        if self.client is not None:
            try:
                await self.client.close()
                log.info("Milvus 连接已关闭")
            except Exception as e:
                log.error(f"关闭 Milvus 连接时出错: {e}")
            finally:
                self.client = None


milvus_client = MilvusManager()
