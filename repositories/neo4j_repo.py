from typing import LiteralString, cast

from neo4j import AsyncDriver, AsyncManagedTransaction
from schemas.neo4j import (
    RELATIONSHIP_TYPES,
    MilvusEntityAddSchema,
    MilvusRelationAddSchema,
)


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

    async def add_nodes_relation(
        self,
        entities: list[MilvusEntityAddSchema],
        relations: list[MilvusRelationAddSchema],
        chunk_id: str,
        product_name: str,
    ):
        """统一添加节点和关系"""

        # 1.要么全部插入成功，要么就全部失败， -- 开启mysql类似事务的语法 ,neo4j中开启事务用execute_write
        async def _write_nodes_relations(
            tx: AsyncManagedTransaction,
            entities: list[MilvusEntityAddSchema],
            relations: list[MilvusRelationAddSchema],
            chunk_id,
            product_name,
        ):
            # 1.添加chunk节点 , 节点有两种类型,一种是Chunk,一种是Entity
            merge_chunk_cypher = """
                MERGE (c:Chunk {id:$chunk_id}) 
                SET c.product_name = $product_name
            """
            # 1.1. 托管写事务中运行Cypher唯一的入口就是 await tx.run
            await tx.run(
                merge_chunk_cypher, chunk_id=chunk_id, product_name=product_name
            )
            # 2.创建Entity 另一种节点类型就是Entity , 创建chunk下的entity
            # 无论抽离出来的是什么类型的实体，存到neo4j或者数据表的时候，系统都会自动加一个统一的分类标签，叫Entity
            for entity in entities:
                name = entity.entity_name
                type_ = entity.entity_type
                desc = entity.description

                # MERGE 如果有就更新,没有就新增,最后再根据传入的type_ 给这个节点动态打上一个标签
                merge_entity_cypher = cast(
                    LiteralString,  # 类型断言：告诉类型检查器"这是个字面量字符串"
                    # 属性值可以 $
                    # 节点标签 只能 用f-string拼
                    # 关系类型 也只能用 f-string拼
                    # 属性名 也是
                    f"""
                    MERGE (e:Entity {{entity_name:$name,product_name:$product_name}})
                        ON CREATE SET 
                            e.chunk_id = $chunk_id,
                            e.description=$desc
                        ON MATCH SET
                            e.description=$desc
                        SET e:`{type_}`

                """,
                )
                await tx.run(
                    merge_entity_cypher,
                    name=name,
                    chunk_id=chunk_id,
                    product_name=product_name,
                    desc=desc,
                )
                # 3.将Chunk和Entity进行绑定 ,
                # 找到chunk节点的id和实体的chunk_id 进行匹配,匹配到了把
                link_chunk_node_cypher = """
                    MATCH (c:Chunk {id:$chunk_id,product_name:$product_name})
                    MATCH (e:Entity {entity_name:$name,product_name:$product_name})
                    MERGE (e)-[:MENTIONS]->(c)
                """
                await tx.run(
                    link_chunk_node_cypher,
                    chunk_id=chunk_id,
                    product_name=product_name,
                    name=name,
                )
            # 4.实体和实体的联系
            for relation in relations:
                rel_type = relation.relationship
                rel_start = relation.source
                rel_end = relation.target
                # 如果实体名称相同的话
                entity_rel_cypher = cast(
                    LiteralString,
                    f"""
                        MATCH (s:Entity {{entity_name:$rel_start,product_name:$product_name}})
                        MATCH (t:Entity {{entity_name:$rel_end,product_name:$product_name}})
                        MERGE (s)-[:`{rel_type}`]->(t)
                    """,
                )
                await tx.run(
                    entity_rel_cypher,
                    rel_start=rel_start,
                    rel_end=rel_end,
                    product_name=product_name,
                )

        async with self.driver.session() as session:
            await session.execute_write(
                _write_nodes_relations,
                entities=entities,
                relations=relations,
                chunk_id=chunk_id,
                product_name=product_name,
            )
