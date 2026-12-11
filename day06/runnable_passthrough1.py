from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from dotenv import load_dotenv
import os

load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("NO API KEY FOUND")

model = "qwen/qwen3.8-27b"

llm = ChatGroq(model=model, api_key=my_api_key)

parser = StrOutputParser()

#################################################

prompt1 = PromptTemplate.from_template("Tell me a joke")

prompt2 = PromptTemplate.from_template("print the joke: {joke} and in one line explain what is {topic}")

################################################

chain = prompt1 | llm | parser | RunnableLambda(lambda x: {"joke": x, "topic": "AI"}) | prompt2 | llm | parser

result = chain.invoke({})

print(result)