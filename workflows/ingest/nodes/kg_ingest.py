from schemas.ingest import IngestGraphStateSchema, IngestWriterSchema
from langgraph.config import get_stream_writer


async def kg_ingest(state: IngestGraphStateSchema):
    """添加知识图谱节点"""
    writer = get_stream_writer()
    writer(IngestWriterSchema(node="kg_ingest", status="running"))

    # 1.将识别到的产品从neo4j和 milvus中删除

    # 2.调用大模型，针对每一个markdownchunk提取product和relation

    # 3.将提取到的product，relation存储到neo4j中

    # 4.将product存储到milvus中
