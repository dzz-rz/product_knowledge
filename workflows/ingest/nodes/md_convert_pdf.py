import httpx
from langgraph.config import get_stream_writer

from clients.mineru_client import AsyncMinerUParser
from schemas.ingest import IngestGraphStateSchema, IngestWriterSchema


async def md_convert_pdf(state: IngestGraphStateSchema):
    """pdf转md文档"""
    writer = get_stream_writer()
    writer(IngestWriterSchema(node="md_convert_pdf", status="running"))

    parser = AsyncMinerUParser()
    try:
        async with httpx.AsyncClient(timeout=parser.timeout) as client:
            upload_dict = await parser._request_upload_url(
                client=client, file_name=state.file_path.name
            )

            await parser._upload_file(
                client=client,
                upload_url=upload_dict["file_urls"][0],
                file_path=state.file_path,
            )

            full_zip_url = await parser._poll_batch_result(
                client=client,
                batch_id=upload_dict["batch_id"],
            )

            md_path = await parser._download_and_extract(
                client=client,
                zip_url=full_zip_url,
                output_dir=state.md_dir,
                stem=state.file_path.name,
            )
            writer(IngestWriterSchema(node="md_convert_pdf", status="success"))
            return {"pdf_to_md_path": md_path}
    except Exception as e:
        writer(IngestWriterSchema(node="md_convert_pdf", status="failed", error=str(e)))
        return {"should_continue": False, "error": str(e)}
