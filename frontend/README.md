# PDF RAG 前端

一个用 uv 启动的静态页面（FastAPI 挂载 `static/`），页面直连后端 `http://127.0.0.1:8000`。

## 启动

```bash
# 1. 先启动后端（项目根目录的 backend/）
cd ../backend
uv run fastapi run main.py --port 8000

# 2. 启动前端
cd ../frontend
uv sync
uv run python main.py
```

打开 http://127.0.0.1:8001

- 后端地址写死在 `static/app.js` 的 `BACKEND_URL` 常量里，需要的话改这一行。
- 前端端口可用 `FRONTEND_PORT=xxxx uv run python main.py` 修改；若修改端口，后端的 CORS 目前是 `allow_origins=["*"]`，无需额外配置。

## 功能

- **上传页**：选择/拖拽 PDF 后自动上传，按 8 个解析节点显示进度条；全部完成后显示「已成功上传」。
- **问答页**：左侧白色 AI 气泡、右侧蓝色用户气泡；流式拼接答案；底部输入框 + 发送按钮（Enter 发送，Shift+Enter 换行）。
- 底部固定「上传」「问答」两个导航按钮。
