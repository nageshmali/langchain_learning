from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os

load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("No Api key found")

model = "qwen/qwen3.8-27b"

llm = ChatGroq(model=model,api_key=my_api_key)

result = llm.invoke("What is environment of remote jobs in India.")

print(result.content)