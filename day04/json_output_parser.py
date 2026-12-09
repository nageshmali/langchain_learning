from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

model = "qwen/qwen3.8-27b"
my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("NO API KEY FOUND")

llm = ChatGroq(model=model, api_key=my_api_key, max_tokens=500)

parser = JsonOutputParser()

# Invoke LLM
response = llm.invoke("""
Give information about Python.

Return ONLY a valid JSON object with these fields:
name, type, use.
""")

print(response.content)

# Parse the response
result = parser.invoke(response)

print(result)
print(type(result))
