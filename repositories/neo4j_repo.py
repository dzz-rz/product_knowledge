from typing import LiteralString, cast

from neo4j import AsyncDriver, AsyncManagedTransaction
from schemas.neo4j import (
    RELATIONSHIP_TYPES,
    MilvusEntityAddSchema,
    MilvusRelationAddSchema,
    Neo4jEntitiesLinkChunk,
    Neo4jEntity,
    Neo4jOneJumpNode,
    Neo4jWeightEntities,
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

    async def delete_by_product(self, product_name: str):
        """根据产品名称删除实体"""
        async with self.driver.session() as session:
            delete_by_product_cypher = """
                MATCH (e:Entity {product_name:$product_name})
                DETACH DELETE e
            """
            await session.run(delete_by_product_cypher, product_name=product_name)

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
                    // 找到对应的实体(符合实体名称和产品名称相同的情况下)
                    MERGE (e:Entity {{entity_name:$name,product_name:$product_name}})
                        // 只在节点第一次被创建时使用
                        ON CREATE SET 
                            e.chunk_id = $chunk_id,
                            e.description=$desc
                        // 如果这个实体存在的话,就用新提取的描述覆盖旧的
                        ON MATCH SET // 用MATCH 表示如果碰到了顺手更新一下
                        // 实体只存一份,但是可以连多个chunk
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
                # 找到chunk节点的id和实体的chunk_id 进行匹配,匹配到了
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

    async def search_nodes(
        self, entity_name: str, product_name: str
    ) -> Neo4jEntity | None:
        """搜索出符合条件的实体"""
        # 1. 找到对应的实体，映射出要返回的内容
        async with self.driver.session() as session:
            match_nodes_cypher = """
                MATCH (e:Entity)
                WHERE e.entity_name=$entity_name AND e.product_name=$product_name
                RETURN e.entity_name AS name,e.product_name AS product_name,
                       e.description AS description , e.chunk_id AS chunk_id,
                       labels(e) AS labels       
                LIMIT 1
                
            """
            result = await session.run(
                match_nodes_cypher, entity_name=entity_name, product_name=product_name
            )
            records = await result.data()  # list[dict]

            if not records:
                return None

            record = records[0]
            # 取下一个用next
            all_label = record["labels"]  # type: ignore
            # next 从all_label中找到第一个不是Entity的标签，如果没有的话，那么就是None
            other_labels = next(
                (label for label in all_label if label != "Entity"), None
            )
            return Neo4jEntity(
                product_name=product_name,
                entity_name=entity_name,
                description=record["description"],
                entity_type=other_labels,
                chunk_id=record["chunk_id"],
            )

    async def search_node_one_jump(self, entities: list[Neo4jEntity], limit: int = 50):
        """获取和种子节点的一跳内的节点
        就是search_nodes 函数获取的都是目标种子节点，那么和目标种子节点 用一条边联系的就是 一跳节点

        1.去重：
        2.结构一致：在neo4j存储的结构是啥样子的，那么拿到就是啥样子的
        3.邻居节点：A-[r]->B  ，就是种子节点可以作为head节点也可以作为tail节点
        """
        one_jump_nodes_list: list[Neo4jOneJumpNode] = []
        # seed_relations 存储已经查找出来的边 (prodcut_name,head,tail,rel_type)
        seed_relations: set[tuple[str, str, str, str]] = set()
        async with self.driver.session() as session:
            one_jump_nodes_cypher = """
                MATCH (seed:Entity {entity_name:$entity_name,product_name:$product_name})-[r]-(nbr:Entity)
                WHERE type(r) <> 'MENTIONS'
                RETURN 
                CASE WHEN startNode(r)=seed THEN seed.entity_name ELSE nbr.entity_name END AS head_name,
                CASE WHEN startNode(r)=seed THEN coalesce(seed.description ,'') ELSE coalesce(nbr.description,'')  END AS head_description,
                type(r) AS rel_type,
                CASE WHEN startNode(r)=seed THEN nbr.entity_name ELSE seed.entity_name END AS tail_name,
                CASE WHEN startNode(r)=seed THEN coalesce(nbr.description,'') ELSE coalesce(seed.description,'') END AS tail_description
                LIMIT $limit
            """
            for entity in entities:
                entity_name = entity.entity_name
                product_name = entity.product_name
                # 1.1 找到对应的种子节点，排除掉Entity和Chunk之间的关系
                # WHERE type(r) <> 'MENTIONS' 获取关系r的类型， <> :不等于
                # startNode 获取r的起始节点
                # coalesce(seed.desctiption,'') 如果desctiption不在就返回 ''

                result = await session.run(
                    one_jump_nodes_cypher,
                    entity_name=entity_name,
                    product_name=product_name,
                    limit=limit,
                )
                records = await result.data()

                for record in records:
                    head_name = record["head_name"]
                    tail_name = record["tail_name"]
                    rel_type = record["rel_type"]
                    # 去重 , 产品名称头尾关系条件 这四个相同情况下只能有一条
                    unique_key = (entity.product_name, head_name, tail_name, rel_type)
                    if unique_key not in seed_relations:
                        one_jump_nodes_list.append(
                            Neo4jOneJumpNode(
                                head_description=record["head_description"],
                                head_name=head_name,
                                rel_type=rel_type,
                                tail_name=tail_name,
                                tail_description=record["tail_description"],
                                product_name=entity.product_name,
                            )
                        )
        return one_jump_nodes_list

    async def search_weight_entities_chunks(
        self, entities_weight: list[Neo4jWeightEntities], limit: int = 50
    ):
        """
        根据种子节点和一跳节点，可以获取对应的chunk的id ，然后就可以从milvus通过id获取对应的chunk

        种子节点：根据用户问题从milvus实体库中检索出来的
        """

        async with self.driver.session() as session:
            # 1.把满足条件的chunk拿出来,传来的是列表，就用 UNWIND
            # 传入一批带权重的实体，找到关联的Chunk，根据实体的权重给Chunk打分，最后按照从高到低排序截取前N个
            weight_entities_chunk_id_cypher = """
                // 传入参数并展开 用UNWIND
                UNWIND $entities_weight AS es
                // 把展开的每一行的参数进行匹配
                MATCH (e:Entity {entity_name:es.entity_name,product_name:es.product_name})-[r:MENTIONS]->(c:Chunk {product_name:es.product_name})
                // 聚合计算，把命中这个chunk的所有实体的权重加起来， 会把MATCH 所有的结果都拿到，再去WITH执行
                // 权重计算就是 weight相加
                WITH c, sum(es.weight) AS score, count(c) AS cnt
                // 返回
                RETURN c.id AS chunk_id, c.product_name AS product_name,score,cnt
                // 排序
                ORDER BY score DESC , cnt DESC
                LIMIT $limit
            """
            # Neo4jEntitiesLinkChunk
            result = await session.run(
                weight_entities_chunk_id_cypher,
                entities_weight=[entity.model_dump() for entity in entities_weight],
                limit=limit,
            )
            records = await result.data()
            items_list: list[Neo4jEntitiesLinkChunk] = []
            for record in records:
                items_list.append(
                    Neo4jEntitiesLinkChunk(
                        chunk_id=record["chunk_id"],
                        score=record["score"],
                        product_name=record["product_name"],
                    )
                )
            return items_list
