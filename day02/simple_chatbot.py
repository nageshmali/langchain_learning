from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os

load_dotenv()
my_api_key = os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("API KEY NOT FOUND")

model = "qwen/qwen3.8-27b"

llm = ChatGroq(model=model, api_key=my_api_key)


while True:
    user_input = input("You : ")
    if user_input == "exit":
        break
    result = llm.invoke(user_input)
    print("AI : ", result.content)


# You : hello
# AI :  Hello! How can I help you today?
# You : hwo are u
# AI :  I'm doing well, thanks for asking! How are you doing?
# You : great
# AI :  Thanks! I'm ready to help. What would you like to work on today?
# You : add 2 and 3
# AI :  2 + 3 = 5
# You : add 5 in it
# AI :  It looks like you haven't provided the number or context to which you want to add 5.

# Could you please clarify? For example:
# - Add 5 to a specific number (e.g., "add 5 to 10")
# - Add 5 to a variable or expression
# - Add 5 to a list or array

# Let me know and I’ll help! 😊
# You : exit

# so here is the problem in which there is no way that llm has access to previous message, it cannot understand "it" in add 5 to it. 