import os
import sys
import json
import asyncio
from contextlib import AsyncExitStack

from openai import AsyncOpenAI
from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

load_dotenv()

client = AsyncOpenAI(base_url=os.getenv("BASE_URL"), api_key=os.getenv("API_KEY"))

MAX_STEPS = 5

SYSTEM_MESSAGE = {
    "role": "system",
    "content": (
        "You are a helpful assistant for Gushwork Technologies employees. "
        "Use search_knowledge_base ONLY for questions about Gushwork's own policies, benefits, "
        "leave, medical cover, HR, hiring, or internal processes. "
        "General knowledge questions, including technology topics such as AWS, Python or Docker, "
        "must be answered from your own knowledge WITHOUT calling the tool. "
        "For company questions, answer ONLY from the text the tool returns, and cite the source "
        "like (leave_policy.pdf p.3). "
        "If the returned text does not answer the question, say exactly: "
        "I could not find this in the knowledge base. "
        "Keep answers under 100 words."
    ),
}

messages = [SYSTEM_MESSAGE]


async def stream_chat(history, tools):
    stream = await client.chat.completions.create(
        model=os.getenv("MODEL"),
        messages=history,
        tools=tools,
        stream=True,
    )

    full_response = ""
    calls = {}
    label_printed = False

    async for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta

        if delta.content:
            if not label_printed:
                print("🤖 Assistant: ", end="", flush=True)
                label_printed = True
            print(delta.content, end="", flush=True)
            full_response += delta.content

        # tool call arrives in pieces; stitch them together by index
        for tc in delta.tool_calls or []:
            entry = calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
            if tc.id:
                entry["id"] = tc.id
            if tc.function and tc.function.name:
                entry["name"] += tc.function.name
            if tc.function and tc.function.arguments:
                entry["arguments"] += tc.function.arguments

    if label_printed:
        print()

    return full_response, [calls[k] for k in sorted(calls)]


async def main():
    async with AsyncExitStack() as stack:  # what is asyncwxitstack
        # start mcp_server.py as a subprocess and talk to it over stdio
        params = StdioServerParameters(
            command=sys.executable, args=["mcp_server.py"]
        )  # StdioServerParameters
        read, write = await stack.enter_async_context(stdio_client(params))
        session = await stack.enter_async_context(ClientSession(read, write))
        await session.initialize()

        # ask the server what tools it has, convert to OpenAI's format
        listed = await session.list_tools()
        tools = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.inputSchema,
                },
            }
            for t in listed.tools
        ]
        print("Connected. Tools:", [t.name for t in listed.tools])

        while True:
            user_input = await asyncio.to_thread(input, "\n Me: ")
            if user_input.lower() in ["exit", "quit", "bye", "goodbye"]:
                break

            messages.append({"role": "user", "content": user_input})

            for step in range(MAX_STEPS):
                text, tool_calls = await stream_chat(messages, tools)

                if not tool_calls:
                    messages.append({"role": "assistant", "content": text})
                    break

                # record that the model asked for tools
                messages.append(
                    {
                        "role": "assistant",
                        "content": text or None,
                        "tool_calls": [
                            {
                                "id": c["id"],
                                "type": "function",
                                "function": {
                                    "name": c["name"],
                                    "arguments": c["arguments"],
                                },
                            }
                            for c in tool_calls
                        ],
                    }
                )

                # run each requested tool through MCP
                for c in tool_calls:
                    args = json.loads(c["arguments"] or "{}")
                    print(f"  🔎 {c['name']}({args})")
                    result = await session.call_tool(c["name"], args)
                    output = "\n".join(
                        part.text for part in result.content if part.type == "text"
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": c["id"],
                            "content": output,
                        }
                    )
                # loop again: the model now sees the tool output and answers


asyncio.run(main())
