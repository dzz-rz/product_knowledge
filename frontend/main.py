"""PDF RAG 前端：用 uv 启动一个静态页服务。

运行：
    uv sync
    uv run python main.py

默认端口 8001，可通过 FRONTEND_PORT 环境变量修改。
浏览器会直连后端 http://127.0.0.1:8000（后端已在 main.py 中开启 CORS）。
"""
import os
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="PDF RAG Frontend")
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=os.environ.get("FRONTEND_HOST", "127.0.0.1"),
        port=int(os.environ.get("FRONTEND_PORT", "8001")),
    )
