from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity

embedding = HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")

documents = [
    "Python is a popular programming language used in AI and web development.",
    "Machine learning enables computers to learn patterns from data.",
    "LangChain is a framework for building applications using language models.",
    "Football is a sport played between two teams of eleven players.",
    "Vector databases store and retrieve high-dimensional embeddings efficiently."
]

document_vectors = embedding.embed_documents(documents)

query = input("Enter your query : ")

query_vector = embedding.embed_query(query)


#####################################
# cosine

scores = cosine_similarity(
    [query_vector],
    document_vectors
)[0]


best_index = scores.argmax()

print("\nMost relevant document:")
print(documents[best_index])
print(f"\nSimilarity score: {scores[best_index]:.4f}")


