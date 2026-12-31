from dotenv import load_dotenv
load_dotenv()

from langchain.chat_models import init_chat_model
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import ChatPromptTemplate

data =TextLoader("document-loader/notes.txt")

template = ChatPromptTemplate.from_messages(
    [("system","You are an Ai that summarizes data."),
     ("human","{data}")]
)

docs = data.load()
 
model = init_chat_model("openai/gpt-oss-20b", model_provider= "groq")

prompt = template.format_messages(data = docs[0].page_content)
response = model.invoke(prompt)
print(response.content)