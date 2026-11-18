from pathlib import Path

from pydantic import BaseModel, ConfigDict
from omegaconf import OmegaConf


class AgentConfig(BaseModel):
    base_url: str
    api_key: str
    model: str
    model_config = ConfigDict(from_attributes=True)


class LLMConfig(AgentConfig):
    pass


class VLMConfig(AgentConfig):
    pass


class BianlianConfig(BaseModel):
    base_url: str
    api_key: str
    model_config = ConfigDict(from_attributes=True)


class MineruConfig(BaseModel):
    base_url: str
    token: str
    model_config = ConfigDict(from_attributes=True)


class MinioConfig(BaseModel):
    endpoint: str
    access_key: str
    secret_key: str
    bucket_name: str
    secure: bool  # False走http
    model_config = ConfigDict(from_attributes=True)


class FileConfig(BaseModel):
    enabled: bool  # 3.1 是否启用文件输出
    filepath: str  # 3.2 日志文件的具体保存路径
    max_bytes: int  # 10MB 大小，超过就切分
    backup_count: int  # 保留 5 个历史文件（rag.log.1, rag.log.2...）
    model_config = ConfigDict(from_attributes=True)


class LogConfig(BaseModel):
    name: str
    level: str
    file: FileConfig
    model_config = ConfigDict(from_attributes=True)


class MilvusConfig(BaseModel):

    host: str
    port: int
    user: str
    password: str
    model_config = ConfigDict(from_attributes=True)


class PostgreConfig(BaseModel):
    host: str
    port: int
    user: str
    password: str
    database: str
    model_config = ConfigDict(from_attributes=True)


class WebConfig(BaseModel):
    ensure_web_btn: bool


class Neo4jConfig(BaseModel):
    host: str
    port: int
    user: str
    password: str
    database: str
    model_config = ConfigDict(from_attributes=True)


class RAGConfig(BaseModel):
    bailian: BianlianConfig
    llm: LLMConfig
    vlm: VLMConfig
    mineru: MineruConfig
    minio: MinioConfig
    log: LogConfig
    milvus: MilvusConfig
    postgre: PostgreConfig
    web: WebConfig
    neo4j: Neo4jConfig
    model_config = ConfigDict(from_attributes=True)


config_path = Path(__file__).parent / "app_config.yaml"

# 把yaml文件读成字典
yaml_data = OmegaConf.load(config_path)

# 把字典转为对象
app_config = RAGConfig(**yaml_data)
