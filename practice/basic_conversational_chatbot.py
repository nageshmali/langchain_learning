from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()

model = "qwen/qwen3.8-27b"

my_api_key = os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("NO API KEY FOUND")


template = ChatPromptTemplate([
    ("system", "You are a helpful AI chat assistant in the domain of Finance."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{user_input}")
])


chat_history = []


llm = ChatGroq(model=model, api_key=my_api_key)


while True:
    user_input = input("You : ")
    if user_input == "exit":
        break

    prompt = template.invoke({
        "chat_history" : chat_history,
        "user_input" : user_input
    })

    result = llm.invoke(prompt)

    print(result.content)

    chat_history.append(HumanMessage(content=user_input))
    chat_history.append(AIMessage(content=result.content))
    

print(chat_history)