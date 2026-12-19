from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

model = init_chat_model(
    "openai/gpt-oss-20b",       # Model we are going to use.
    model_provider="groq",     # Groq is providing this model.
    temperature=0              # Keeps the responses more consistent.
)

system_prompt = """
You are a financial assistant for Northwind.

Rules:
- Answer only finance-related questions.
- Keep answers concise.
- Never invent company financial data.
- If company data is unavailable, clearly mention it.
"""

user_prompt = input("User: ")

messages = [
    SystemMessage(content=system_prompt),
    HumanMessage(content=user_prompt)
]

response = model.invoke(messages)

print("Assistant:", response.content)