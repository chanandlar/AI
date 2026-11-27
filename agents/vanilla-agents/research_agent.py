import os
import sys
import json
import requests
from datetime import datetime
from openai import OpenAI

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)

MODEL = "openrouter/free"

def search_wikipedia(query):
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{query.replace(' ', '_')}"
    try:
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            data = r.json()
            return json.dumps({
                "title": data.get("title", ""),
                "summary": data.get("extract", "No summary found.")[:800]
            })
        return json.dumps({"error": f"Page not found for '{query}'"})
    except Exception as e:
        return json.dumps({"error": str(e)})

def calculate(expression):
    try:
        allowed = set("0123456789+-*/.() ")
        if not all(c in allowed for c in expression):
            return json.dumps({"error": "Invalid characters in expression"})
        result = eval(expression)
        return json.dumps({"expression": expression, "result": round(result, 6)})
    except Exception as e:
        return json.dumps({"error": str(e)})

def get_current_date():
    return json.dumps({"datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})



NATIVE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_wikipedia",
            "description": "Search Wikipedia for information about a topic.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Topic to search for"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Arithmetic calculations",
            "parameters":{
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description" : "arithmetic expressions like 5 + (3 * 2) etc"}
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_date",
            "description": "gets the current date",
            "parameters":{
                "type": "object",
                "properties": {}
            }
        }
    }
]

TOOL_FNS = {
    "search_wikipedia" : search_wikipedia,
    "get_current_date" : get_current_date,
    "calculate" : calculate
}

def run_agent(user_query, max_iterations=50, verbose=True):
    messages = [
        {"role": "system", "content": "You are a helpful research assistant. Use tools to find information and answer questions thoroughly."},
        {"role": "user", "content": user_query}
    ]
    for i in range(max_iterations):
        if i>0 and i%5 == 0:
            print(f"\n--- Summarizing context at iteration {i} ---")
            summarized_context = summarizeContext(messages)
            print(f"Summary: {summarized_context[:300]}")
            print(f"Messages before summarization: {len(messages)}")
            messages = [
                {"role": "system", "content": "You are a helpful research assistant. Use tools to find information and answer questions thoroughly."},
                {"role": "assistant", "content": summarized_context}
            ]
            print(f"Messages after summarization: {len(messages)}")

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
                    print(f"Result: {result}")
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })
    return {"answer": "Max iterations reached", "iterations": max_iterations}

def summarizeContext(messages):
    msgsToSummarize = []
    for msg in messages:
        if msg["role"] != "system":
            msgsToSummarize.append(msg)
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
              {"role": "user", "content": "Summarize this conversation:\n" + json.dumps(msgsToSummarize)}
          ],
        temperature=0,
    )
    return response.choices[0].message.content


if len(sys.argv) < 2:
    print("Usage: python research_agent.py \"your question here\"")
    sys.exit(1)

query = " ".join(sys.argv[1:])
run_agent(query)




