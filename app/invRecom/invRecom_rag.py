import os
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

def build_rag_system():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    txt_path = os.path.normpath(os.path.join(base_dir, "../../rag/은행상품_설명.txt"))

    with open(txt_path, "r", encoding="utf-8") as f:
        bank_text = f.read()

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = splitter.create_documents([bank_text])
    embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key)
    vectorstore = FAISS.from_documents(docs, embeddings)
    llm = ChatOpenAI(model="gpt-4o-mini", openai_api_key=openai_api_key, temperature=0.8)

    return RetrievalQA.from_chain_type(llm=llm, retriever=vectorstore.as_retriever())
