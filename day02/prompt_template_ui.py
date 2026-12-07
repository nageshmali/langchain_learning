from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate



## generally used for single turn standalone query


load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("No api key found")

model = "qwen/qwen3.8-27b"

llm = ChatGroq(model=model,api_key=my_api_key, max_tokens=800)


####### Static prompt #############################
# result = llm.invoke("Tell me about cricket")

# print(result.content)


###################################################
# Dynamic Prompts


paper_input = input("Enter paper title : ")
style_input = input("Enter style for response (detailed, simple, mathematical) : ")
length_input = input("Enter length for output (short, medium, long) : ")

# template
template = PromptTemplate(
    template="""
Please summarize the research paper titled "{paper_input}" with the following specifications:
Explanation Style: {style_input}  
Explanation Length: {length_input}  
1. Mathematical Details:  
   - Include relevant mathematical equations if present in the paper.  
   - Explain the mathematical concepts using simple, intuitive code snippets where applicable.  
2. Analogies:  
   - Use relatable analogies to simplify complex ideas.  
If certain information is not available in the paper, respond with: "Insufficient information available" instead of guessing.  
Ensure the summary is clear, accurate, and aligned with the provided style and length.
""",
input_variables=['paper_input', 'style_input','length_input'],
validate_template=True # optional
)


prompt = template.invoke({
    "paper_input": paper_input,
    "style_input": style_input,
    "length_input": length_input}
)

result = llm.invoke(prompt)
print(result.content)
