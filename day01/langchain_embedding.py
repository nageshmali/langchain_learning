from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")


# ###### Single document#################
# query = "What is Capital of Russia?"

# vector_query = embeddings.embed_query(query)
# print("Length of vector:", len(vector_query))
# print("Vector:", vector_query)



#########Multiple documents###############
documents = [
    "Hello, my name is Nagesh",
    "I work in HCLTech",
    "I will get a remote Job"
]

document_embeddings = embeddings.embed_documents(documents)
print("Length of document embeddings:",len(document_embeddings))
print("Length of one document embedding:",len(document_embeddings[0]))
print("ALL embeddings of 3 vectors:", document_embeddings)