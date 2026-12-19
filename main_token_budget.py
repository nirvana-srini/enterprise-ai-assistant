import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage, trim_messages
from langchain_core.messages.utils import count_tokens_approximately

# A deliberately small input budget so trimming is easy to observe.
TOKEN_BUDGET = 200
SYSTEM_PROMPT = """You are Northwind's financial assistant.
Answer finance questions concisely. Acknowledge introductions and answer
questions about information shared in the visible conversation.
Decline unrelated topics. Never invent missing facts or company figures.
If required information is missing, ask the user for it."""


def prepare_input(history, question):
    """Preserve the system prompt and current question. Trim older turns."""
    required = [history[0], question]
    if count_tokens_approximately(required) > TOKEN_BUDGET:
        return []

    return trim_messages(
        history + [question],
        max_tokens=TOKEN_BUDGET,
        token_counter=count_tokens_approximately,
        strategy="last",
        include_system=True,
        start_on="human",
        allow_partial=False,
    )


def chat(model):
    history = [SystemMessage(content=SYSTEM_PROMPT)]
    print(f"Northwind | Estimated input budget: {TOKEN_BUDGET} tokens")
    print("Type exit to quit or /context to inspect the last model input.")
    last_input = []

    while True:
        try:
            user_input = input("\nUser: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if user_input.lower() == "exit":
            break
        if not user_input:
            continue
        if user_input == "/context":
            for message in last_input:
                print(f"{message.type}: {message.content}")
            continue

        question = HumanMessage(content=user_input)
        trimmed = prepare_input(history, question)
        if not trimmed:
            print("The question and system prompt exceed the budget. Shorten the question.")
            continue

        original = history + [question]
        print(f"Messages before -> after: {len(original)} -> {len(trimmed)}")
        print(f"Estimated input tokens: {count_tokens_approximately(original)}"
              f" -> {count_tokens_approximately(trimmed)}")

        try:
            response = model.invoke(trimmed)
        except Exception as exc:
            print(f"Model request failed ({type(exc).__name__}). Check your API key, "
                  "model name, connection and rate limits.")
            continue

        # Keep complete successful turns in memory for this session.
        history.extend([question, response])
        last_input = trimmed
        print("Assistant:", response.content)
        if response.usage_metadata:
            print("Provider usage:", response.usage_metadata)


def main():
    load_dotenv()
    model = init_chat_model(model=os.getenv("MODEL_NAME"), model_provider="groq", temperature=0)
    chat(model)


if __name__ == "__main__":
    main()
