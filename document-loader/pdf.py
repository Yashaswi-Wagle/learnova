from langchain_community.document_loaders import PyPDFLoader

data = PyPDFLoader("document-loader/GRU.pdf")

docs = data.load()

print(len(docs))
print(docs[14])