from pathlib import Path

import aiofiles


async def load_prompt(name: str):
    prompt_path = Path(__file__).parent / "prompts" / f"{name}.md"
    async with aiofiles.open(prompt_path, mode="r", encoding="utf-8") as f:
        return await f.read()
