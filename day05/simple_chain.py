from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
import os

load_dotenv()

model = "qwen/qwen3.8-27b"

my_api_key = os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("NO API KEY FOUND")

llm = ChatGroq(model=model, api_key=my_api_key)


prompt = PromptTemplate.from_template("Tell me 2 intresting facts about {topic} in one line.")

parser = StrOutputParser()

chain = prompt | llm | parser

result = chain.invoke({"topic" : "Blackhole"})

print(result)
print("############################")
chain.get_graph().print_ascii()