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
- Answer finance-related questions.
- Acknowledge user introductions.
- Answer questions about information shared
  during the current conversation.
- Decline unrelated general knowledge questions.
- Never invent company financial data.
- Keep answers concise.
"""

messages = [
    SystemMessage(content=system_prompt)
]

while True:

    user_input = input("User: ")

    if user_input.lower() == "exit":
        break

    messages.append(HumanMessage(content=user_input))
    response = model.invoke(messages)

    messages.append(response)
    print("Assistant:", response.content)
    print("Message Count:", len(messages))
    print("Token Usage:", response.usage_metadata)