from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("simple_two_page_document.pdf")

documents = loader.load()

print(len(documents))
print(documents[0].page_content)
print(documents[1].metadata)