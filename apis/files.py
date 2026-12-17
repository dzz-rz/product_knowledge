"""MinIO 对象读取代理。

桶默认私有，而回答里的图片是 http://localhost:9000/rag-bucket/xxx.jpg 直链，
浏览器加载 <img> 时不会带 MinIO 签名（403）。查询时后端把这类地址改写成
/files/<object_name>，由这里带签名取对象后返回给浏览器，桶无需公开。
"""

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from clients.minio_client import PureHTTPMinioClient
from utils.log import log

router = APIRouter(prefix="/files")

minio_client = PureHTTPMinioClient()


@router.get("/{object_name:path}")
async def get_file(object_name: str):
    try:
        content, media_type = await minio_client.download_file(object_name)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="文件不存在")
    except Exception as e:
        log.error(f"读取 MinIO 对象失败: {e}")
        raise HTTPException(status_code=502, detail="读取对象存储失败")

    return Response(
        content=content,
        media_type=media_type,
        headers={"Cache-Control": "public, max-age=86400"},
    )
