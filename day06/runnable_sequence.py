from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os
from langchain_core.runnables import RunnableSequence

load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("NO API KEY FOUND")

model = "qwen/qwen3.8-27b"

llm = ChatGroq(model = model, api_key=my_api_key, max_tokens=500)

parser = StrOutputParser()

prompt = PromptTemplate.from_template(
    "Hello, explain about {topic} in just 2 sentences, bullet points."
)

# chain = prompt | llm | parser

chain = RunnableSequence(prompt, llm, parser)

result = chain.invoke({
    "topic" : "AI"
})

print(result)
chain.get_graph().print_ascii()