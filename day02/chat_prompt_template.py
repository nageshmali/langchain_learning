import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()

# Initialize the LLM
llm = ChatGroq(
    model="qwen/qwen3.8-27b",
    api_key=os.getenv("GROQ_API_KEY")
)

# Create a chat prompt template
chat_template = ChatPromptTemplate([
    ("system", "You are a helpful AI assistant. Answer in simple language."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{user_input}")
])

chat_history = []

# Chatbot loop
while True:

    user_input = input("\nYou: ")
    

    if user_input.lower() == "exit":
        print("Chatbot: Goodbye!")
        break

    # Fill the template with user input
    prompt = chat_template.invoke({
        "user_input": user_input,
        "chat_history" : chat_history
    })

    # Send the formatted prompt to the LLM
    response = llm.invoke(prompt)

    print("Chatbot:", response.content)

    chat_history.append(HumanMessage(content=user_input))
    chat_history.append(AIMessage(content=response.content))
