from contextlib import asynccontextmanager

from fastapi import FastAPI

from apis import router
from clients.postgre_client import postgre_client
from clients.milvus_client import milvus_client
from extractors.product_extractor import VectorChunk, VectorProduct


@asynccontextmanager
async def lifespan(_: FastAPI):
    await postgre_client.startup()
    await milvus_client.startup()
    chunk_repo = VectorChunk(milvus_client.client)
    product_repo = VectorProduct(milvus_client.client)
    await chunk_repo.create_collection()
    await product_repo.create_collection()
    yield
    await postgre_client.shutdown()


app = FastAPI(lifespan=lifespan)
app.include_router(router)
