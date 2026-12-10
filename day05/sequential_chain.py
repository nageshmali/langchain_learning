from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os


load_dotenv()

model = "qwen/qwen3.8-27b"

my_api_key = os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("NO API KEY FOUND")

llm = ChatGroq(model=model, api_key=my_api_key, max_tokens=500)

parser = StrOutputParser()


prompt1 = PromptTemplate.from_template(
    "Give me detailed report on {topic}."
)

prompt2 = PromptTemplate.from_template(
    "Generate a 3 line summary from the given text : {text}"
)


chain = prompt1 | llm | parser | prompt2 | llm | parser

result = chain.invoke({"topic" : "Remote jobs in india."})

print(result)

chain.get_graph().print_ascii()