import json

from schemas.query import QueryGraphStateSchema, QueryWriterSchema, WebSearchChunkSchema
from langgraph.config import get_stream_writer
from langchain_mcp_adapters.client import MultiServerMCPClient
from conf import app_config
from utils.log import log


async def web_search(state: QueryGraphStateSchema):
    """网络检索：从网络中找到该问题的答案
    阿里云百炼平台 找到 MCP市场 ，搜索网络搜索
    和 langchain中基于网络搜索的一个插件 langchain_mcp_adapters
    """

    writer = get_stream_writer()
    writer(QueryWriterSchema(node="web_search", status="running"))

    if not app_config.web.ensure_web_btn:
        writer(QueryWriterSchema(node="web_search", status="success"))
        return {"should_continue": True, "web_search_results": []}
    query = state.rewritten_query
    client = MultiServerMCPClient(
        {
            "qianwen_websearch": {
                "transport": "streamable_http",
                "url": "https://maas.qianwenaiapi.com/api/v1/mcps/WebSearch/mcp",
                "headers": {
                    "Authorization": f"Bearer {app_config.bailian.api_key}"  # api_key 就是你的 DASHSCOPE_API_KEY
                },
            }
        }
    )
    # 获取工具
    tools = await client.get_tools()

    if tools:
        search_tool = tools[0]
        try:
            result = await search_tool.ainvoke({"query": query})
            # log.info(result)
            text = result[0]["text"]
            data_dict = json.loads(text)
            pages = data_dict.get("pages", [])
            web_contents = []
            for idx, page in enumerate(pages, 1):
                title = page.get("title", "无标题")
                snippet = page.get("snippet", "")
                url = page.get("url", "")
                web_contents.append(
                    WebSearchChunkSchema(title=title, snippet=snippet, url=url, id=idx)
                    # f"[{idx}] 标题: {title}\n内容: {snippet}\n来源: {url}"
                )
            # final_context = "\n\n".join(web_contents)

            writer(QueryWriterSchema(node="web_search", status="success"))
            return {"should_continue": True, "web_search_results": web_contents}
            # if
        except Exception as e:
            writer(QueryWriterSchema(node="web_search", status="failed", error=str(e)))
            return {"should_continue": False, "error": str(e)}
    else:
        error = "未找到工具"
        writer(QueryWriterSchema(node="web_search", status="failed", error=error))
        return {"should_continue": False, "error": error}
