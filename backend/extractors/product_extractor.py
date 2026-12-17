# 产品
import json

from pymilvus import AnnSearchRequest, AsyncMilvusClient, DataType, WeightedRanker

from schemas.ingest import (
    IngestMdChunkSchema,
    VectorProductInsertSchema,
    VectorProductSearchSchema,
)
from schemas.neo4j import MilvusEntityInsertSchema, MilvusEntitySearchSchema
from schemas.query import VectorChunkSearchSchema
from utils.l2_normalize import normalize_sparse_dict_async
from utils.log import log


class VectorProduct:
    collection_name = "product_collection"

    def __init__(self, client: AsyncMilvusClient):
        self.client = client

    async def drop_collection(self):
        if await self.client.has_collection(self.collection_name):
            await self.client.drop_collection(self.collection_name)

    async def create_collection(self):
        """创建"""
        if await self.client.has_collection(self.collection_name):
            return
        schemas = self.client.create_schema(
            auto_id=True, enable_dynamic_field=True  # 开启动态字段
        )
        schemas.add_field(
            field_name="id", datatype=DataType.INT64, is_primary=True, auto_id=True
        )
        # 文件名
        schemas.add_field(
            field_name="file_name", datatype=DataType.VARCHAR, max_length=255
        )
        # 提取出来的产品名
        schemas.add_field(
            field_name="product_name", datatype=DataType.VARCHAR, max_length=65535
        )
        # 稠密向量
        schemas.add_field(
            field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024
        )
        # 稀疏向量
        schemas.add_field(
            field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR
        )

        # 索引
        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name="dense_vector",
            index_type="HNSW",
            index_name="dense_vector_index",
            metric_type="COSINE",
            params={
                "M": 16,  # 每个节点的最大出度（连接数）。范围一般在 4-64，16是常用均衡值。
                "efConstruction": 200,  # 建索引时的动态候选列表大小。越大建索引越慢，但精度越高。
            },
        )
        index_params.add_index(
            field_name="sparse_vector",
            index_type="SPARSE_INVERTED_INDEX",
            index_name="sparse_vector_index",
            metric_type="IP",
            params={
                "drop_ratio_build": 0.2  # 建索引时丢弃小权重的比例（0.2 表示丢弃 20% 的小值，加速构建）
            },
        )
        await self.client.create_collection(
            collection_name=self.collection_name,
            schema=schemas,
            index_params=index_params,
        )

    async def insert_data(self, product: VectorProductInsertSchema):
        """插入数据"""
        # 1.先删除同名产品
        res = await self.client.delete(
            self.collection_name,
            filter=f'file_name == "{product.file_name}" and product_name == "{product.product_name}"',
        )
        print("删除结果", res)
        # 把稀疏向量的值进行归一化
        product.sparse_vector = await normalize_sparse_dict_async(product.sparse_vector)
        # pydantic转为字典
        # 插入
        await self.client.insert(self.collection_name, data=[product.model_dump()])

        # 强制加载
        await self.client.load_collection(self.collection_name)

    async def search_product(
        self,
        dense_vectors: list[list[float]],
        sparse_vectors: list[dict[int, float]],
        limit: int = 5,
    ):
        """查询产品"""

        dense_req = AnnSearchRequest(
            data=dense_vectors,
            anns_field="dense_vector",
            param={"metric_type": "COSINE"},
            limit=limit,
        )
        # 稀疏向量做归一化
        sparse_vectors_list = []
        for vector in sparse_vectors:
            res = await normalize_sparse_dict_async(vector)
            sparse_vectors_list.append(res)
        sparse_req = AnnSearchRequest(
            data=sparse_vectors_list,
            anns_field="sparse_vector",
            param={"metric_type": "IP"},
            limit=limit,
        )
        ranker = WeightedRanker(0.8, 0.2, norm_score=True)

        # 联合查询
        result = await self.client.hybrid_search(
            self.collection_name,
            reqs=[dense_req, sparse_req],
            ranker=ranker,
            limit=limit,
            output_fields=["product_name"],
        )

        items: list[VectorProductSearchSchema] = []
        for products in result:
            for product in products:
                items.append(
                    VectorProductSearchSchema(
                        id=product["id"],
                        distance=product["distance"],
                        product_name=product.get("entity", {}).get("product_name", ""),
                    )
                )

        return items


class VectorChunk:
    collection_name = "chunk_collection"

    def __init__(self, client: AsyncMilvusClient):
        self.client = client

    async def drop_collection(self):
        if await self.client.has_collection(self.collection_name):
            await self.client.drop_collection(self.collection_name)

    async def delete_data(self, file_name: str):
        """删除相同文件名称下的所有内容"""
        await self.client.delete(
            self.collection_name, filter=f'file_name == "{file_name}"'
        )

    async def create_collection(self):
        """创建"""
        if await self.client.has_collection(self.collection_name):
            return

        schemas = self.client.create_schema(auto_id=True)
        schemas.add_field(
            field_name="id", datatype=DataType.INT64, is_primary=True, auto_id=True
        )

        # chunk的title
        schemas.add_field(field_name="title", datatype=DataType.VARCHAR, max_length=255)
        # 文件名称
        schemas.add_field(
            field_name="file_name", datatype=DataType.VARCHAR, max_length=255
        )
        schemas.add_field(
            field_name="chunk_id", datatype=DataType.VARCHAR, max_length=65535
        )
        schemas.add_field(
            field_name="file_url", datatype=DataType.VARCHAR, max_length=1000
        )
        # 产品名称
        schemas.add_field(
            field_name="product_name", datatype=DataType.VARCHAR, max_length=65535
        )
        # 文件内容
        schemas.add_field(
            field_name="content", datatype=DataType.VARCHAR, max_length=65535
        )
        schemas.add_field(
            field_name="header_chunk_index",
            datatype=DataType.INT64,
        )
        schemas.add_field(
            field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024
        )
        schemas.add_field(
            field_name="sparse_vector",
            datatype=DataType.SPARSE_FLOAT_VECTOR,
        )

        index_params = self.client.prepare_index_params()

        index_params.add_index(
            field_name="dense_vector",
            index_type="HNSW",
            index_name="dense_vector_index",
            metric_type="COSINE",
            params={"M": 16, "efConstruction": 200},
        )
        index_params.add_index(
            field_name="sparse_vector",
            index_type="SPARSE_INVERTED_INDEX",
            index_name="sparse_vector_index",
            metric_type="IP",
            params={"drop_ratio_build": 0.2},
        )
        await self.client.create_collection(
            self.collection_name, schema=schemas, index_params=index_params
        )

    async def insert_data(self, chunks: list[IngestMdChunkSchema]):
        """插入向量值"""
        # await self.client.delete(
        #     self.collection_name,
        #     filter=f'file_name == "{chunk.file_name}" and header_chunk_index == {chunk.header_chunk_index}',
        # )

        # 稀疏向量归一化
        for chunk in chunks:

            assert chunk.sparse_vector is not None
            chunk.sparse_vector = await normalize_sparse_dict_async(chunk.sparse_vector)

        data_dicts = [chunk.model_dump() for chunk in chunks]
        # pydantic转为对象
        await self.client.insert(self.collection_name, data=data_dicts)

        # 强制加载
        await self.client.load_collection(self.collection_name)

    async def search_data(
        self,
        products_names: list[str],
        dense_vectors: list[list[float]],
        sparse_vectors: list[dict[int, float]],
        limit: int = 5,
    ):
        # 要对稀疏向量做归一化
        normalize_sparse_vectors = []
        for vector in sparse_vectors:
            res = await normalize_sparse_dict_async(vector)
            normalize_sparse_vectors.append(res)

        expr = f"product_name in {json.dumps(products_names,ensure_ascii=False)}"

        dense_req = AnnSearchRequest(
            data=dense_vectors,
            anns_field="dense_vector",
            param={"metric_type": "COSINE"},
            expr=expr,
            limit=limit,
        )
        sparse_req = AnnSearchRequest(
            data=normalize_sparse_vectors,
            anns_field="sparse_vector",
            limit=limit,
            expr=expr,
            param={"metric_type": "IP"},
        )
        ranker = WeightedRanker(0.5, 0.5, norm_score=True)
        results = await self.client.hybrid_search(
            self.collection_name,
            reqs=[dense_req, sparse_req],
            ranker=ranker,
            limit=limit,
            output_fields=[
                "title",
                "file_name",
                "chunk_id",
                "product_name",
                "content",
                "header_chunk_index",
                "file_url",
            ],
        )
        list_items: list[VectorChunkSearchSchema] = []
        for products in results:  # [[]]
            for product in products:
                list_items.append(
                    VectorChunkSearchSchema(
                        id=product["id"],
                        distance=product["distance"],
                        title=product["entity"]["title"],
                        file_name=product["entity"]["file_name"],
                        chunk_id=product["entity"]["chunk_id"],
                        product_name=product["entity"]["product_name"],
                        content=product["entity"]["content"],
                        header_chunk_index=product["entity"]["header_chunk_index"],
                        file_url=product["entity"]["file_url"],
                    )
                )
        return list_items

    # 因为milvus的SDK设计的就是 批量优先
    async def search_chunk(self, chunk_ids: list[str]):
        """根据id查找对应的chunk"""
        expr = f"chunk_id in {json.dumps(chunk_ids,ensure_ascii=False)}"
        result = await self.client.query(
            self.collection_name,
            filter=expr,
            output_fields=[
                "title",
                "file_name",
                "file_url",
                "product_name",
                "content",
                "id",
                "chunk_id",
            ],
        )
        items: list[VectorChunkSearchSchema] = []
        for row in result:  # [{}]
            items.append(
                VectorChunkSearchSchema(
                    id=row["id"],
                    distance=0.0,
                    title=row["title"],
                    file_name=row["file_name"],
                    chunk_id=row["chunk_id"],
                    product_name=row["product_name"],
                    content=row["content"],
                    file_url=row["file_url"],
                )
            )
        return items


class VectorEntity:

    collection_name = "entity_collection"

    def __init__(self, client: AsyncMilvusClient):
        self.client = client

    async def drop_collection(self):
        if await self.client.has_collection(self.collection_name):
            await self.client.drop_collection(self.collection_name)

    async def create_collection(self):
        if await self.client.has_collection(self.collection_name):
            return
        # 创建
        schemas = self.client.create_schema(
            auto_id=True, enable_dynamic_field=True  # 开启动态字段
        )
        schemas.add_field(
            field_name="id", datatype=DataType.INT64, is_primary=True, auto_id=True
        )
        schemas.add_field(
            field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024
        )
        schemas.add_field(
            field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR
        )
        schemas.add_field(
            field_name="chunk_id", datatype=DataType.VARCHAR, max_length=65535
        )
        schemas.add_field(
            field_name="entity_name", datatype=DataType.VARCHAR, max_length=65535
        )
        # 这个实体所在的产品名称
        schemas.add_field(
            field_name="product_name", datatype=DataType.VARCHAR, max_length=65535
        )

        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name="dense_vector",
            index_type="HNSW",
            index_name="dense_vector_index",
            metric_type="COSINE",
            params={"M": 16, "efConstruction": 200},
        )
        index_params.add_index(
            field_name="sparse_vector",
            index_type="SPARSE_INVERTED_INDEX",
            index_name="sparse_vector_index",
            metric_type="IP",  # 用什么样子去量它们之间的距离或者相似度
            params={"drop_ratio_build": 0.2},
        )
        await self.client.create_collection(
            self.collection_name, schema=schemas, index_params=index_params
        )

    async def delete_entities_by_product(self, product_name: str):
        """删除product_name下的所有实体"""
        await self.client.delete(
            self.collection_name, filter=f'product_name == "{product_name}"'
        )

    async def insert_collection(self, entities: list[MilvusEntityInsertSchema]):
        """插入内容 一次性添加多条，添加多条比较好，不然就浪费了批量能力

        插入的时候需要chunk_id ，这是因为 一个chunk会识别出好几个实体，需要用chunk_id来定位
        """
        # 对每个实体的稀疏向量进行归一化
        for entity in entities:
            assert entity.sparse_vector is not None, "entity.sparse_vector is None"
            entity.sparse_vector = await normalize_sparse_dict_async(
                entity.sparse_vector
            )

        data_dicts = [entity.model_dump() for entity in entities]

        # 插入
        await self.client.insert(self.collection_name, data=data_dicts)

        # 强制加载
        await self.client.load_collection(self.collection_name)

    async def search_data(
        self,
        product_names: list[str],
        sparse_vectors: list[dict[int, float]],
        dense_vectors: list[list[float]],
        limit: int = 5,
    ):
        """搜索
        args:
            product_names:产品名称
        """
        expr = f"product_name in {json.dumps(product_names,ensure_ascii=False)}"
        dense_req = AnnSearchRequest(
            data=dense_vectors,
            anns_field="dense_vector",
            param={"metric_type": "COSINE"},
            limit=limit,
            filter=expr,
        )
        # 稀疏向量归一化
        sparse_vectors_list = []
        for vectors in sparse_vectors:
            sparse_vectors_list.append(await normalize_sparse_dict_async(vectors))
        sparse_req = AnnSearchRequest(
            data=sparse_vectors_list,
            anns_field="sparse_vector",
            param={"metric_type": "IP"},
            limit=limit,
            filter=expr,
        )
        # norm_score=True 把各路检索结果加权合并前， 先对每一路的原始分数做归一化
        ranker = WeightedRanker(0.4, 0.6, norm_score=True)

        results = await self.client.hybrid_search(
            self.collection_name,
            reqs=[dense_req, sparse_req],
            ranker=ranker,
            output_fields=["chunk_id", "entity_name", "product_name"],
            limit=limit,
        )
        list_items: list[MilvusEntitySearchSchema] = []
        for entities in results:
            for entity in entities:
                distance = entity["distance"]
                if distance < 0.5:
                    continue
                list_items.append(
                    MilvusEntitySearchSchema(
                        id=entity["id"],
                        distance=entity["distance"],
                        chunk_id=entity["entity"]["chunk_id"],
                        entity_name=entity["entity"]["entity_name"],
                        product_name=entity["entity"]["product_name"],
                    )
                )
        return list_items
