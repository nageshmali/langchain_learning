from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings

# Initialize embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Sample document
text = """
Machine learning is a branch of artificial intelligence.
It enables computers to learn patterns from data.
Supervised learning is one of the major types of machine learning.
It uses labelled datasets to train models.
Classification and regression are common supervised learning tasks.

Deep learning is another important area of artificial intelligence.
It uses neural networks with multiple layers.
Convolutional neural networks are commonly used in computer vision.
They are particularly useful for image classification and object detection.

Databases are used to store and manage structured information.
SQL is a popular language used to interact with relational databases.
Database indexing improves the speed of data retrieval.
Indexes help databases locate records without scanning every row.
"""

# Initialize semantic splitter
splitter = SemanticChunker(
    embeddings,
    breakpoint_threshold_type="percentile"
)

# Split the text
chunks = splitter.split_text(text)

# Display results
print("Total chunks:", len(chunks))

for i, chunk in enumerate(chunks):
    print(f"\n========== CHUNK {i+1} ==========")
    print(chunk)
