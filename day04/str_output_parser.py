from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = "qwen/qwen3.8-27b"
my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("NO API KEY FOUND")

llm = ChatGroq(model=model, api_key=my_api_key, max_tokens=500)


parser = StrOutputParser()
# Invoke LLM
response = llm.invoke("Explain LangChain in 2 lines.")
print(response.content)

# Parse the response
result = parser.invoke(response)

print(result)
print(type(response.content))
print(type(result))