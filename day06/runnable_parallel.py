from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

load_dotenv()

model = "qwen/qwen3.8-27b"

my_api_key = os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("NO API KEY FOUND")

llm = ChatGroq(model=model, api_key=my_api_key)

parser = StrOutputParser()

###################################################

prompt1 = PromptTemplate.from_template(
    "Write one twitter post about the topic {topic}"
)

prompt2 = PromptTemplate.from_template(
    "Write one linkedin post about the topic {topic}"
)

###################################################

twitter_chain = prompt1 | llm | parser
linkedin_chain = prompt2 | llm | parser

###############################################

parallel_chain = RunnableParallel(
    tweet = twitter_chain,
    linkedin = linkedin_chain
)

result = parallel_chain.invoke({"topic" : "AI"})
print("Tweet : ", result['tweet'])
print()
print("LinkedIn : ", result['linkedin'])

parallel_chain.get_graph().print_ascii()