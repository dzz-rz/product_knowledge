from hashlib import file_digest
import json
from pathlib import Path

import aiofiles

from agents.chain import ainvoke_llm_json
from utils.log import log


async def test():
    file_dir = Path(__file__).parent / "md_down" / "new_md.md"
    async with aiofiles.open(file_dir, mode="r", encoding="utf-8") as fp:
        md_content = await fp.read()

    resp = await ainvoke_llm_json("rag_generate", {"md_content": md_content})
    log.info(resp)


if __name__ == "__main__":
    import asyncio

    asyncio.run(test())
