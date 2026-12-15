import os
import uuid
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from qdrant_client import QdrantClient, models

#################################################

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found!")

if not QDRANT_URL or not QDRANT_API_KEY:
    raise ValueError("QDRANT credentials not found!")

####################################################

llm = ChatGroq(
    model="qwen/qwen3.8-27b",
    api_key=GROQ_API_KEY,
    temperature=0
)

###########################################

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

##########################################

client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY
)

collection_name = "ipl_players"
print("Connected to Qdrant Cloud")

################################################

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

##############################################

vector_store = QdrantVectorStore(
    client=client,
    collection_name=collection_name,
    embedding=embeddings
)

###############################################

doc1 = Document(
    page_content="Virat Kohli is one of the most successful and consistent batsmen in IPL history. Known for his aggressive batting style and fitness, he has led the Royal Challengers Bangalore in multiple seasons.",
    metadata={"team": "Royal Challengers Bangalore"}
)

doc2 = Document(
    page_content="Rohit Sharma is the most successful captain in IPL history, leading Mumbai Indians to five titles. He's known for his calm demeanor and ability to play big innings under pressure.",
    metadata={"team": "Mumbai Indians"}
)

doc3 = Document(
    page_content="MS Dhoni, famously known as Captain Cool, has led Chennai Super Kings to multiple IPL titles. His finishing skills, wicketkeeping, and leadership are legendary.",
    metadata={"team": "Chennai Super Kings"}
)

doc4 = Document(
    page_content="Jasprit Bumrah is considered one of the best fast bowlers in T20 cricket. Playing for Mumbai Indians, he is known for his yorkers and death-over expertise.",
    metadata={"team": "Mumbai Indians"}
)

doc5 = Document(
    page_content="Ravindra Jadeja is a dynamic all-rounder who contributes with both bat and ball. Representing Chennai Super Kings, his quick fielding and match-winning performances make him a key player.",
    metadata={"team": "Chennai Super Kings"}
)

docs = [doc1, doc2, doc3, doc4, doc5]

# Qdrant supports UUID or integer point IDs.
# Generate deterministic UUIDs for each player.

ids = [
    str(uuid.uuid5(uuid.NAMESPACE_DNS, f"ipl-player-{i}"))
    for i in range(1, 6)
]


####################################################

vector_store.add_documents(
    documents=docs,
    ids=ids
)

print("Documents added successfully!")

#############################################

records, _ = client.scroll(
    collection_name=collection_name,
    limit=100,
    with_payload=True,
    with_vectors=True
)

print("\n========== STORED DOCUMENTS ==========")

for record in records:
    print("ID:", record.id)
    print("Document:", record.payload["page_content"])
    print("Metadata:", record.payload["metadata"])
    print("Embedding:", record.vector)
    print("-" * 60)


#################################################

print("\n========== SIMILARITY SEARCH ==========")

results = vector_store.similarity_search(
    query="Who among these are a bowler?",
    k=2
)

for doc in results:
    print("Document:", doc.page_content)
    print("Metadata:", doc.metadata)
    print("-" * 60)


####################################################
print("\n========== SIMILARITY SEARCH WITH SCORES ==========")

results = vector_store.similarity_search_with_score(
    query="Who among these are a bowler?",
    k=2
)

for doc, score in results:
    print("Document:", doc.page_content)
    print("Metadata:", doc.metadata)
    print("Score:", score)
    print("-" * 60)


#######################################################
print("\n========== UPDATING DOCUMENT ==========")

updated_doc1 = Document(
    page_content="Virat Kohli, the former captain of Royal Challengers Bangalore (RCB), is renowned for his aggressive leadership and consistent batting performances. He holds the record for the most runs in IPL history, including multiple centuries in a single season. Despite RCB not winning an IPL title under his captaincy, Kohli's passion and fitness set a benchmark for the league. His ability to chase targets and anchor innings has made him one of the most dependable players in T20 cricket.",
    metadata={"team": "Royal Challengers Bangalore"}
)

vector_store.add_documents(
    documents=[updated_doc1],
    ids=[ids[0]]
)

print("Document updated successfully!")

###############################################

print("\n========== DELETING DOCUMENT ==========")

vector_store.delete(ids=[ids[0]])

print("Document deleted successfully!")