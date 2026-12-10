from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableBranch
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
import os

load_dotenv()

model = "qwen/qwen3.8-27b"

my_api_key = os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("API KEY NOT FOUND")

llm = ChatGroq(model=model, api_key=my_api_key, max_tokens=1000)

prompt = PromptTemplate.from_template("Hello")

parser = StrOutputParser()

#####################################################
# 1. Simple explanation chain

simple_prompt = PromptTemplate.from_template(
    """
    Explain {topic} in very simple language.
    Assume the reader is a complete beginner.
    Use a simple example.
    """
)

simple_chain = simple_prompt | llm | parser

# 2. Technical explanation chain

technical_prompt = PromptTemplate.from_template(
    """
    Explain {topic} in technical detail.
    Cover its internal working, architecture,
    important concepts and practical examples.
    """
)

technical_chain = technical_prompt | llm | parser

################################################
# 3. Interview preparation chain

interview_prompt = PromptTemplate.from_template(
    """
    Explain {topic} from an interview perspective.
    Include important interview questions and answers.
    """
)

interview_chain = interview_prompt | llm | parser

################################################

conditional_chain = RunnableBranch(
    (lambda x:x["style"] == "simple", simple_chain),
    (lambda x:x["style"] == "technical", technical_chain),
    interview_chain
)

####################################

result = conditional_chain.invoke({
    "topic" : "LangChain",
    "style" : "simple"
})


print(result)
conditional_chain.get_graph().print_ascii()