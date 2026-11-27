import os
import sys
import re
import time
import json
import requests
from openai import OpenAI

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)

MODEL = "openrouter/free"


def fetch_webpage(url):
    try:
        time.sleep(1)
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"}
        r = requests.get(url, timeout=10, headers=headers)
        if r.status_code == 200:
            # remove script and style blocks entirely before stripping tags
            text = re.sub(r"<(script|style)[^>]*>.*?</(script|style)>", " ", r.text, flags=re.DOTALL)
            text = re.sub(r"<[^>]+>", " ", text)
            text = re.sub(r"\s+", " ", text).strip()
            return json.dumps({"url": url, "content": text[:3000]})
        return json.dumps({"error": f"HTTP {r.status_code} for {url}"})
    except Exception as e:
        return json.dumps({"error": str(e)})


NATIVE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "fetch_webpage",
            "description": "Fetch and read the content of any webpage given its URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Full URL to fetch, e.g. 'https://example.com'"}
                },
                "required": ["url"]
            }
        }
    }
]

TOOL_FNS = {
    "fetch_webpage": fetch_webpage,
}


def run_agent(user_query, max_iterations=10, verbose=True):
    messages = [
        {"role": "system", "content": "You are a helpful research assistant. Use fetch_webpage to browse URLs and answer questions. Always fetch real content before answering."},
        {"role": "user", "content": user_query}
    ]

    for i in range(max_iterations):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=NATIVE_TOOLS,
            temperature=0,
        )

        msg = response.choices[0].message
        finish = response.choices[0].finish_reason

        if finish == "stop":
            if verbose:
                print(f"\nFinal Answer: {msg.content}")
            return {"answer": msg.content, "iterations": i + 1}

        elif finish == "tool_calls":
            messages.append(msg)
            for tc in msg.tool_calls:
                fn_name = tc.function.name
                fn_args = json.loads(tc.function.arguments) if tc.function.arguments else {}
                if verbose:
                    print(f"\nTool: {fn_name}({fn_args})")
                result = TOOL_FNS[fn_name](**fn_args)
                if verbose:
                    print(f"Result preview: {result[:200]}")
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })

    return {"answer": "Max iterations reached", "iterations": max_iterations}


if len(sys.argv) < 2:
    print("Usage: python web_agent.py \"your question here\"")
    sys.exit(1)

query = " ".join(sys.argv[1:])
run_agent(query)