import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.runnables import RunnableBranch, RunnablePassthrough
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = "qwen/qwen3.8-27b"

my_api_key = os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("NO API KEY FOUND")

llm = ChatGroq(model=model, api_key=my_api_key)

parser = StrOutputParser()

####################################################

prompt1 = PromptTemplate.from_template("Generate a detailed report on the topic : {topic}")
prompt2 = PromptTemplate.from_template("Generate a summary from the provided text : {text}")

generate_report_chain = prompt1 | llm | parser

#####################################################

branching_chain = RunnableBranch(
    (lambda x: len(x.split()) > 300, prompt2 | llm | parser),
    RunnablePassthrough()
)


#####################################################

final_chain = generate_report_chain | branching_chain

result = final_chain.invoke({"topic" : "In Office vs Remote Jobs"})
print(result)

final_chain.get_graph().print_ascii()
