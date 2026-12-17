from .prompts import load_prompt
from langchain_core.prompts import PromptTemplate
from .llms import llm_client
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser


async def ainvoke_llm_str(prompt_name: str, kwargs: dict):
    prompt = await load_prompt(prompt_name)
    prompt_template = PromptTemplate.from_template(prompt)
    chain = prompt_template | llm_client | StrOutputParser()
    result = await chain.ainvoke(kwargs)
    return result


async def ainvoke_llm_json(prompt_name: str, kwargs: dict):
    prompt = await load_prompt(prompt_name)
    prompt_template = PromptTemplate.from_template(prompt)
    chain = prompt_template | llm_client | JsonOutputParser()
    result = await chain.ainvoke(kwargs)
    return result


async def astream_llm(prompt_name: str, kwargs: dict):
    prompt = await load_prompt(prompt_name)
    prompt_template = PromptTemplate.from_template(prompt)
    chain = prompt_template | llm_client
    async for chunk in chain.astream(kwargs):
        """
        'xxx'
        [{'type':'text','text':'xxx'}
        'xxx'
        ]
        """
        content = getattr(chunk, "content", None)
        if content is None:
            continue
        if isinstance(content, str):
            if content:
                yield content
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    yield block.get("text")
                elif isinstance(block, str):
                    yield block
