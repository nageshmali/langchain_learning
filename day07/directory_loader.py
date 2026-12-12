from langchain_community.document_loaders import DirectoryLoader, TextLoader

loader = DirectoryLoader(
    path="text_files",
    glob="*.txt",
    loader_cls=TextLoader
)

documents = loader.load()

print(len(documents))
print(documents[0])
print(documents[1])