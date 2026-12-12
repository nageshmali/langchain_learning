from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("sample.pdf")

documents = loader.load()

text = "fdcnijndsjincj nejfngjernrfjn vjsnvnqdn vncjncwnfnwefb ncbjndonqefdnef owefnwencipa"

splitter = CharacterTextSplitter(
    chunk_size = 100,
    chunk_overlap = 0,
    separator = ''
)

# result = splitter.split_text(text)
# print(result)

result = splitter.split_documents(documents)
print(len(result))
print(result[0].page_content)