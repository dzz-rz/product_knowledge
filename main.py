from fastapi import FastAPI
import uvicorn
from apis import router

app = FastAPI()
app.include_router(router)
