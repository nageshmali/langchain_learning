from langchain_community.document_loaders import WebBaseLoader
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

load_dotenv()
my_api_key = os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("NO API KEY")

model = "qwen/qwen3.8-27b"
llm = ChatGroq(model=model, api_key=my_api_key)
parser = StrOutputParser()

url = "https://en.wikipedia.org/wiki/Remote_job_entry"
loader = WebBaseLoader(url)

documents = loader.load()

prompt = PromptTemplate.from_template(
    "Answer the following question : {question} using the provided text : {text}"
)

chain = prompt | llm | parser

result = chain.invoke({
    "question" : "What is this text about",
    "text" : documents[0].page_content
})

print(result)