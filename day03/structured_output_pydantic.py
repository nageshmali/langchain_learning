from pydantic import Field, BaseModel
from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv
from typing import Optional

load_dotenv()

model = "qwen/qwen3.8-27b"
my_api_key = os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("NO API KEY FOUND")


llm = ChatGroq(model=model, api_key=my_api_key)

###################################################

class Student(BaseModel):
    name: str = Field(description="Name of the student")
    marks: list[int] = Field(description="Marks in 2 subjects")
    age: Optional[int] = Field(default=None, description="Age of a student")


structured_model = llm.with_structured_output(Student)

user_review = """Student's name is Nagesh, his marks are 23, 45 in Science and Maths. 
the age of Nagesh is 24.
"""

result = structured_model.invoke(user_review)

print(result)
print(result.model_dump())
print(result.model_dump_json())
