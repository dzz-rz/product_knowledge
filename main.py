from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from apis import router
from clients.neo4j_client import neo4j_client
from clients.postgre_client import postgre_client
from clients.milvus_client import milvus_client
from extractors.product_extractor import VectorChunk, VectorProduct


@asynccontextmanager
async def lifespan(_: FastAPI):
    await postgre_client.startup()
    await milvus_client.startup()
    await neo4j_client.startup()
    chunk_repo = VectorChunk(milvus_client.client)
    product_repo = VectorProduct(milvus_client.client)
    await chunk_repo.create_collection()
    await product_repo.create_collection()
    yield
    await neo4j_client.close()
    await postgre_client.shutdown()


app = FastAPI(lifespan=lifespan)

# 本地开发时允许前端（默认 8001 端口）跨域直连
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
