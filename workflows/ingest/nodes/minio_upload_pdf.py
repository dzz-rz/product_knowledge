from schemas.ingest import IngestGraphStateSchema, IngestWriterSchema

from langgraph.config import get_stream_writer


async def minio_upload_pdf(state: IngestGraphStateSchema):
    """pdf保存minio"""
    writer = get_stream_writer()
    writer(IngestWriterSchema(node="minio_upload_pdf", status="running"))
