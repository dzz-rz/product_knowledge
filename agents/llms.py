from langchain_openai import ChatOpenAI
from conf import app_config

llm_client = ChatOpenAI(
    base_url=app_config.llm.base_url,
    api_key=app_config.llm.api_key,
    model=app_config.llm.model,
)

vlm_client = ChatOpenAI(
    base_url=app_config.vlm.base_url,
    api_key=app_config.vlm.api_key,
    model=app_config.vlm.model,
)
