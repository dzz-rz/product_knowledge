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


class MinioConfig(BaseModel):
    endpoint: str
    access_key: str
    secret_key: str
    bucket_name: str
    secure: bool  # False走http


class FileConfig(BaseModel):
    enabled: bool  # 3.1 是否启用文件输出
    filepath: str  # 3.2 日志文件的具体保存路径
    max_bytes: int  # 10MB 大小，超过就切分
    backup_count: int  # 保留 5 个历史文件（rag.log.1, rag.log.2...）


class LogConfig(BaseModel):
    name: str
    level: str
    file: FileConfig


class MilvusConfig(BaseModel):

    host: str
    port: int
    user: str
    password: str


class PostgreConfig(BaseModel):
    host: str
    port: int
    user: str
    password: str
    database: str


class RAGConfig(BaseModel):
    bailian: BianlianConfig
    llm: LLMConfig
    vlm: VLMConfig
    mineru: MineruConfig
    minio: MinioConfig
    log: LogConfig
    milvus: MilvusConfig
    postgre: PostgreConfig


config_path = Path(__file__).parent / "app_config.yaml"

# 把yaml文件读成字典
yaml_data = OmegaConf.load(config_path)

# 把字典转为对象
app_config = RAGConfig(**yaml_data)
