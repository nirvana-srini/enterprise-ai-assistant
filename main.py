from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage, trim_messages
from langchain_core.messages.utils import count_tokens_approximately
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

    trimmed_messages = trim_messages(
        messages,
        max_tokens=6, 
        strategy="last",
        token_counter=len,#counts messages regardless of their individual token sizes.
        include_system=True,
        start_on="human",
        allow_partial=False
    )

    print("\n--- Conversation History ---")
    print("Original:", len(messages))
    print("Trimmed :", len(trimmed_messages))

    for message in trimmed_messages:
        print(message.type, ":", message.content)

    response = model.invoke(trimmed_messages)

    messages.append(response)

    print("\nAssistant:", response.content)
    print("Token Usage:", response.usage_metadata)
    print("-" * 50)