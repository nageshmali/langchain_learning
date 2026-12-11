from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("NO API KEY FOUND")

model = "qwen/qwen3.8-27b"

llm = ChatGroq(model=model, api_key=my_api_key)

parser = StrOutputParser()

###################################################

prompt1 = PromptTemplate.from_template("Hello, tell me a simple english joke.")

prompt2 = PromptTemplate.from_template("Explain the following text : {text}")

####################################################################


chain = prompt1 | llm | parser | prompt2 | llm | parser
result = chain.invoke({})
print(result)

chain.get_graph().print_ascii()

##############################################################

chain1 = prompt1 | llm | parser 
chain2 = prompt2 | llm | parser

final_chain = chain1 | chain2

result = final_chain.invoke({})
print(result)

final_chain.get_graph().print_ascii()