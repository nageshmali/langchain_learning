from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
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

prompt2 = PromptTemplate.from_template("print the joke: {joke} and explain the joke")

################################################

joke_gen_chain = prompt1 | llm | parser

parallel_chain = RunnableParallel(
    joke = RunnablePassthrough(),
    explanation = prompt2 | llm | parser
)


chain = joke_gen_chain | parallel_chain

result = chain.invoke({})
print(result)