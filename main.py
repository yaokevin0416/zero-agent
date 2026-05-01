import asyncio
import os

from dotenv import load_dotenv

from zero_agent import CalculatorTool, OpenAILLM, ReActAgent, ToolRegistry

# Load environment variables from .env file if present
load_dotenv()


async def main() -> None:
    llm = OpenAILLM()
    tools = ToolRegistry()
    tools.register(CalculatorTool())
    agent = ReActAgent(llm=llm, tools=tools)
    result = await agent.run("What is 123 * 456?")
    print(result)


if __name__ == "__main__":
    asyncio.run(main())