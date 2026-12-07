from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

load_dotenv()

model = "qwen/qwen3.8-27b"

my_api_key = os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("NO API KEY FOUND")


llm = ChatGroq(model=model, api_key=my_api_key)

chat_history = [
    SystemMessage(content="You are a helpful AI assistant")
]

while True:
    user_input = input("You : ")
    chat_history.append(HumanMessage(content = user_input))
    if user_input == "exit":
        break

    result = llm.invoke(chat_history)
    chat_history.append(AIMessage(content=result.content))
    print("AI : ", result.content)