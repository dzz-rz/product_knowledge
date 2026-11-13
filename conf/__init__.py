from pathlib import Path

from pydantic import BaseModel
from omegaconf import OmegaConf


class AgentConfig(BaseModel):
    base_url: str
    api_key: str
    model: str


class LLMConfig(AgentConfig):
    pass


class VLMConfig(AgentConfig):
    pass


class BianlianConfig(BaseModel):
    base_url: str
    api_key: str


class MineruConfig(BaseModel):
    base_url: str
    token: str


class RAGConfig(BaseModel):
    bailian: BianlianConfig
    llm: LLMConfig
    vlm: VLMConfig
    mineru: MineruConfig


config_path = Path(__file__).parent / "app_config.yaml"

# 把yaml文件读成字典
yaml_data = OmegaConf.load(config_path)

# 把字典转为对象
app_config = RAGConfig(**yaml_data)
