from neo4j import AsyncDriver, AsyncGraphDatabase

from conf import app_config
from utils.log import log


class Neo4jClient:
    """复用同一个client，在这里设置"""

    # 1.uv add neo4j
    def __init__(self):
        self.config = {
            "uri": f"bolt://${app_config.neo4j.host}:{app_config.neo4j.port}",
            "user": app_config.neo4j.user,
            "password": app_config.neo4j.password,
            "database": app_config.neo4j.database,
        }
        self.driver: AsyncDriver | None = None

    async def startup(self):
        """启动时初始化，创建Driver 并做一次连通性校验"""
        if self.driver is not None:
            return
        uri = self.config.get(
            "uri", f"bolt://${app_config.neo4j.host}:{app_config.neo4j.port}"
        )
        user = self.config.get("user", app_config.neo4j.user)
        password = self.config.get("password", app_config.neo4j.password)

        log.info(f"正在连接neo4j:{uri}")

        # 1.创建driver
        self.driver = AsyncGraphDatabase.driver(uri, auth=(user, password))
        try:
            await self.driver.verify_connectivity()
        except Exception as e:
            log.error(f"Neo4j 连接校验失败: {e}")
            await self.driver.close()
            self.driver = None
            raise
        log.info("Neo4j 初始化完成")

    async def close(self):
        if self.driver is None:
            return
        try:
            await self.driver.close()
            log.info("Neo4j 连接已关闭")
        except Exception as e:
            log.error(f"关闭 Neo4j 连接时出错: {e}")
        finally:
            self.driver = None


neo4j_client = Neo4jClient()
