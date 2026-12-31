from dotenv import load_dotenv
load_dotenv()

from langchain.chat_models import init_chat_model
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain import 
data =PyPDFLoader("document-loader/deeplearning.pdf")

template = ChatPromptTemplate.from_messages(
    [("system","You are an Ai that summarizes data."),
     ("human","{data}")]
)

docs = data.load()
 
splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 100
)

chunks = splitter.split_documents(docs)
model = init_chat_model("openai/gpt-oss-20b", model_provider= "groq")

prompt = template.format_messages(data = docs[0].page_content)
response = model.invoke(prompt)
print(len(docs))


