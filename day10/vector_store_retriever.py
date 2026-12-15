
import os
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document
from qdrant_client import QdrantClient, models

#################################################

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

if not QDRANT_URL or not QDRANT_API_KEY:
    raise ValueError("QDRANT credentials not found!")

#################################################

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

#################################################

client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY
)

collection_name = "ipl_players"

print("Connected to Qdrant Cloud")

#################################################

if client.collection_exists(collection_name):
    client.delete_collection(collection_name)

client.create_collection(
    collection_name=collection_name,
    vectors_config=models.VectorParams(
        size=384,
        distance=models.Distance.COSINE
    )
)

print("Collection created successfully!")

#################################################

vector_store = QdrantVectorStore(
    client=client,
    collection_name=collection_name,
    embedding=embeddings
)

#################################################

doc1 = Document(
    page_content="Virat Kohli is one of the most successful batsmen in IPL history. He represents Royal Challengers Bangalore and is known for his aggressive batting.",
    metadata={"team": "Royal Challengers Bangalore", "role": "Batsman"}
)

doc2 = Document(
    page_content="Rohit Sharma is a successful IPL captain who represents Mumbai Indians. He is known for his batting and leadership.",
    metadata={"team": "Mumbai Indians", "role": "Batsman"}
)

doc3 = Document(
    page_content="MS Dhoni is a legendary wicketkeeper batsman who represents Chennai Super Kings. He is famous for his finishing skills and leadership.",
    metadata={"team": "Chennai Super Kings", "role": "Wicketkeeper"}
)

doc4 = Document(
    page_content="Jasprit Bumrah is an excellent fast bowler who represents Mumbai Indians. He is famous for his yorkers and death-over bowling.",
    metadata={"team": "Mumbai Indians", "role": "Bowler"}
)

doc5 = Document(
    page_content="Ravindra Jadeja is an all-rounder who represents Chennai Super Kings. He contributes through batting, bowling and fielding.",
    metadata={"team": "Chennai Super Kings", "role": "All-rounder"}
)

docs = [doc1, doc2, doc3, doc4, doc5]

#################################################

vector_store.add_documents(documents=docs)

print("Documents added successfully!")

#################################################

print("\n========== VECTOR STORE RETRIEVER ==========")

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

query = "Who are the bowlers in IPL?"

results = retriever.invoke(query)

for index, doc in enumerate(results, start=1):

    print(f"\nDOCUMENT {index}")
    print("Content:", doc.page_content)
    print("Metadata:", doc.metadata)
    print("-" * 60)

#################################################
