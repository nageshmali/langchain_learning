import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("NO API KEY FOUND")

model = "qwen/qwen3.8-27b"

llm = ChatGroq(model=model, api_key=my_api_key)

parser = StrOutputParser()

def word_count(text):
    return len(text.split())

######################################################

prompt = PromptTemplate.from_template("Tell me a joke on the topic: {topic}")

joke_generator_chain = prompt | llm | parser

######################################################

parallel_chain = RunnableParallel(
    joke = RunnablePassthrough(),
    word_count = RunnableLambda(word_count)
)

######################################################

final_chain = joke_generator_chain | parallel_chain

result = final_chain.invoke({"topic" : "AI"})
print(result)