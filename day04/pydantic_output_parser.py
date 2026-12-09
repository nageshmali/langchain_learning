from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser

load_dotenv()

model = "qwen/qwen3.8-27b"
my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("NO API KEY FOUND")

llm = ChatGroq(model=model, api_key=my_api_key, max_tokens=500)

# Define output structure
class Person(BaseModel):
    name: str = Field(description="Person's name")
    age: int = Field(description="Person's age")
    skills: list[str] = Field(description="Person's skills")

parser = PydanticOutputParser(pydantic_object=Person)

# Get formatting instructions
format_instructions = parser.get_format_instructions()

# Invoke LLM
response = llm.invoke(f"""
Extract information about this person:

Nagesh is 24 years old and knows Python, LangChain and FastAPI.

{format_instructions}
""")

print(response.content)

# Parse the response
result = parser.invoke(response)

print(result)
print(type(result))

# Access individual fields
print(result.name)
print(result.age)
print(result.skills)
