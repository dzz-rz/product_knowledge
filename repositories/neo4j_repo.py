from neo4j import AsyncDriver

from clients.neo4j_client import neo4j_client


class Neo4jRepositories:
    def __init__(self, driver: AsyncDriver):
        self.driver = driver

    async def delete_all(
        self,
    ):
        """删除所有"""
        delete_all_cypher = "MATCH (n) DETACH DELETE n"
        async with self.driver.session() as session:
            await session.run(delete_all_cypher)

    # async def add_entities_relation(self,entities:list[])
