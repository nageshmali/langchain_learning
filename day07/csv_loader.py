from langchain_community.document_loaders import CSVLoader

loader = CSVLoader("student_records.csv")

documents = loader.load()

print(len(documents))
print(documents[0])