from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
from dotenv import load_dotenv
import os

load_dotenv()

model = "qwen/qwen3.8-27b"

my_api_key = os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("NO API KEY FOUND")

llm = ChatGroq(model=model, api_key=my_api_key, max_tokens=1000)

parser = StrOutputParser()

###############################################################

# 2. Take notes from user
# --------------------------------------------------

notes = """
Paste your long study notes here.

For example:
LangChain is a framework for developing applications
powered by language models. It provides components
such as prompts, models, output parsers, retrievers
and chains.

LCEL stands for LangChain Expression Language.
It allows developers to combine different components
using the pipe operator.

RunnableParallel allows multiple chains to execute
concurrently using the same input.
"""

############################################################

# 3. First chain: Generate summary

summary_prompt = PromptTemplate.from_template(
    """
    You are a study assistant.

    Read the following notes and generate a clear,
    concise but informative summary.

    Cover all important concepts without losing
    important information.

    Notes:
    {notes}
    """
)

summary_chain = summary_prompt | llm | parser

######################################################

# 4. Second chain: Generate quiz
# --------------------------------------------------

quiz_prompt = PromptTemplate.from_template(
    """
    You are an expert quiz creator.

    Read the following notes and generate exactly
    5 questions to test the learner's understanding.

    Requirements:
    - Each question must have a one-word answer.
    - Questions should cover important concepts.
    - Do not provide multiple-choice options.
    - Display the answer below each question.

    Notes:
    {notes}
    """
)

quiz_chain = quiz_prompt | llm | parser

#####################################################

# 5. Parallel execution

parallel_chain = RunnableParallel(
    summary = summary_chain,
    quiz = quiz_chain
)


############################################

# 6. Merge

merge_prompt = PromptTemplate.from_template(
    """
    You are an expert study material organiser.

    You are given a summary and a quiz generated
    from the same study notes.

    Combine them into one well-organised study document.

    Use this structure:

    1. STUDY SUMMARY
       Include the provided summary.

    2. PRACTICE QUIZ
       Include all 5 questions and their answers.

    Keep the output clean and easy to revise.

    Summary:
    {summary}

    Quiz:
    {quiz}
    """
)

merge_chain = merge_prompt | llm | parser

####################################################
# 7. Complete workflow

final_chain = parallel_chain | merge_chain

result = final_chain.invoke({"notes": notes})

print(result)

###################################################
# 8. Visualise the graph
# --------------------------------------------------

final_chain.get_graph().print_ascii()