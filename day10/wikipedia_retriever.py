from langchain_community.retrievers import WikipediaRetriever

retriever = WikipediaRetriever(
    top_k_results=3,
    lang='en'
)


query = "Remote Jobs in India"

documents = retriever.invoke(query)

print(f"\nTotal documents retrieved: {len(documents)}")

print("*" * 30)
    
for index, doc in enumerate(documents,start=1):
    print(f"Document {index}")
    print("\nContent : ")
    print(doc.page_content)
    print("\nMetadata:")
    print(doc.metadata)