from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict
from omegaconf import OmegaConf

# 敏感配置（密钥、口令）统一放在 backend/.env，
# app_config.yaml 中通过 ${oc.env:变量名} 引用。
# 必须在 OmegaConf 解析插值之前加载，所以放在模块最顶部。
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
if ENV_PATH.exists():
    # override=True：以 .env 为准。系统环境变量里可能残留旧的（已被封禁的）
    # DASHSCOPE_API_KEY，override=False 会让它覆盖 .env，导致 401 API-key is blocked。
    load_dotenv(dotenv_path=ENV_PATH, override=True)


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
