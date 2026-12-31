from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import TextLoader

data = TextLoader("vector-store/notes.txt")
docs = data.load()
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

vector_store = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    persist_directory="./chroma_langchain_db"
)

result = vector_store.similarity_search("How am I?",k=1)

print(result)
