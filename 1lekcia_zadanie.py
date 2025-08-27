import os
import json
import yfinance as yf
from openai import OpenAI
from dotenv import load_dotenv
from curl_cffi import requests

load_dotenv()

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

def get_market_cap(ticker: str):
    session = requests.Session(impersonate="chrome")
    info = yf.Ticker(ticker, session=session).info
    return {"ticker": ticker, "market_cap": info.get("marketCap")}

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_market_cap",
            "description": "Get the market capitalization of a company.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol, e.g. AMZN"
                    }
                },
                "required": ["ticker"],
            },
        },
    }
]

available_functions = {
    "get_market_cap": get_market_cap,
}

class ReactAgent:
    def __init__(self, model: str = "gpt-4o"):
        self.model = model
        self.max_iterations = 10

    def run(self, messages):
        for _ in range(self.max_iterations):
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                parallel_tool_calls=False,
            )
            msg = response.choices[0].message

            if msg.tool_calls:
                messages.append({
                    "role": "assistant",
                    "content": msg.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in msg.tool_calls
                    ],
                })

                for tc in msg.tool_calls:
                    fn = available_functions[tc.function.name]
                    args = json.loads(tc.function.arguments)
                    result = fn(**args)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.function.name,
                        "content": json.dumps(result),
                    })
                continue
            else:
                messages.append({"role": "assistant", "content": msg.content})
                return msg.content
        return "Error: Max iterations reached."

def main():
    agent = ReactAgent()
    messages = [
        {"role": "system", "content": "You are a helpful AI assistant."},
        {"role": "user", "content": "What is the market cap of NVDA?"},
    ]
    result = agent.run(messages)
    print(result)

if __name__ == "__main__":
    main()
