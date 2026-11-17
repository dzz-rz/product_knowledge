from fastapi import APIRouter, FastAPI
from .ingest import router as ingest_router

router = APIRouter()
router.include_router(ingest_router)
