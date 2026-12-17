from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool
from typing import Optional
from utils.log import log
from conf import app_config
from psycopg.rows import DictRow, dict_row


class PostgresManager:
    def __init__(
        self,
        min_size: int = 2,  # psycopg_pool 的默认连接池数量较小，建议从 2 开始
        max_size: int = 10,  # 避免连接数过多导致 PostgreSQL 拒绝连接
    ):
        self.host = app_config.postgre.host
        self.port = app_config.postgre.port
        self.user = app_config.postgre.user
        self.password = app_config.postgre.password
        self.database = app_config.postgre.database
        self.min_size = min_size
        self.max_size = max_size
        self._pool: Optional[AsyncConnectionPool[AsyncConnection[DictRow]]] = None

    @property
    def conninfo(self) -> str:
        """自动拼接 psycopg 需要的连接字符串"""
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.database}"

    async def startup(self):
        """初始化连接池"""
        if self._pool is not None:
            return

        try:
            log.info(f"正在连接 PostgreSQL: {self.host}:{self.port}/{self.database}")
            # 注意：新版 psycopg_pool 推荐 open=False 然后再显式 open
            self._pool = AsyncConnectionPool(
                conninfo=self.conninfo,
                min_size=self.min_size,
                max_size=self.max_size,
                connection_class=AsyncConnection[DictRow],  # 指定行类型
                open=False,
                kwargs={"autocommit": True, "row_factory": dict_row},
            )
            await self._pool.open()

            # 简单验证连接是否可用
            async with self._pool.connection() as conn:
                await conn.execute("SELECT 1")

            log.info("PostgreSQL 初始化完成")
        except Exception as e:
            log.error(f"PostgreSQL 连接失败: {str(e)}")
            raise e

    async def shutdown(self):
        """关闭连接池"""
        if self._pool:
            await self._pool.close()
            self._pool = None
            log.info("PostgreSQL 连接池已关闭")

    @property
    def pool(self) -> AsyncConnectionPool[AsyncConnection[DictRow]]:
        """获取连接池对象（供外部直接使用）"""
        if self._pool is None:
            raise RuntimeError("PostgreSQL 连接池尚未初始化，请先调用 startup()")
        return self._pool


postgre_client = PostgresManager()
