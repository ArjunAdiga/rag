import os

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(base_url=os.getenv("BASE_URL"), api_key=os.getenv("API_KEY"))

messages = []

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
        "like (leave_policy.txt #3). "
        "If the returned text does not answer the question, say exactly: "
        "I could not find this in the knowledge base. "
        "Keep answers under 100 words."
    ),
}

messages = [SYSTEM_MESSAGE]


def stream_chat(history):
    stream = client.chat.completions.create(
        model=os.getenv("MODEL"),
        messages=history,
        stream=True,
    )

    full_response = ""
    calls = {}
    label_printed = False

    try:
        for chunk in stream:
            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta

            if delta.content:
                if not label_printed:
                    print("🤖 Assistant: ", end="", flush=True)
                    label_printed = True
                print(delta.content, end="", flush=True)
                full_response += delta.content
    except KeyboardInterrupt:
        print("\n {Stopped By You}")
        calls = {}

    if label_printed:
        print()

    calls_list = []
    for key in sorted(calls):
        calls_list.append(calls[key])

    return full_response, calls_list


while True:
    user_input = input("\n Me: ")

    if user_input.lower() in ["exit", "quit", "bye", "goodbye"]:
        break

    messages.append({"role": "user", "content": user_input})
    for step in range(MAX_STEPS):
        full_response, tool_calls = stream_chat(messages)

        # msg = response.choices[0].message

        if not tool_calls:
            break

    messages.append({"role": "user", "content": user_input})
