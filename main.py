import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

model = init_chat_model(
    "openai/gpt-oss-20b",       # Model we are going to use.
    model_provider="groq",     # Groq is providing this model.
    temperature=0              # Keeps the responses more consistent.
)

response = model.invoke("What is revenue?")

print(response.content)
print(type(model))
print(type(response))
print(response)
print(response.content)
print(response.response_metadata)
print(response.usage_metadata)