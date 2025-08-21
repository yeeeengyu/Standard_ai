import os
import datetime
import warnings
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pymongo import MongoClient
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from app.schemas import ProductRequest, GradeRequest, InvestRequest, QueryInput
from app.credRate.credRate_prompt import getcreditGrade
from app.credRate.credRate_cal import cal_score, grade_classify
from app.prodRecom.prodrecom_fewshot import get_product_prompt_template
from app.prodRecom.prodrecom_rag import build_rag_system
from app.prodRecom.prodrecom_utils import json_parse
from app.invRecom.invest_recommend import invest
from app.chatbot.chatbot_keyword import get_key, serialize_message
from app.chatbot.chatbot_prompt import chatbot_prompt

qa = build_rag_system()
prompt_template = get_product_prompt_template()
warnings.filterwarnings('ignore', category=DeprecationWarning)
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
app = FastAPI(docs_url="/api/docs", redoc_url="/api/redoc")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173",
                   "https://standard-front-jmhs.vercel.app"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# 금융상품 추천
@app.post("/api/prodRecom", status_code=201)
async def invest_recommend(req: ProductRequest):
    query = prompt_template.format(value= req.value, period=req.period, bank=req.bank, country = req.country)
    res = qa.invoke(query)
    parsed_json = json_parse(res["result"])
    return parsed_json

# 투자 추천
@app.post("/api/invRecom", status_code = 201)
def invest_recommend(data: InvestRequest):
    recommendation = invest(data.interestRate, data.startDate, data.endDate, data.principalGuarantee)
    return recommendation

# 신용등급
@app.post("/api/getGrade", status_code=201)
async def get_grade(data: GradeRequest):
    result = await getcreditGrade(data.PH, data.PH_1, data.DL, data.CHL, data.CAF, data.NCA, data.CUR)
    return result

# 챗봇
llm = ChatOpenAI(model='gpt-4o-mini', api_key=os.environ.get("OPENAI_API_KEY"))
tax_chain = chatbot_prompt | llm | StrOutputParser()
Mongourl= os.environ.get("MONGO_DB_URL")
client = MongoClient(Mongourl)
db = client["chat"]
collection = db["chat_log"]
key_collection = db["keyword"]
messages = collection.find().sort("time",1)

# 불러오기
@app.get("/api/chat")
async def get_chat():
    chat_history = []
    messages = collection.find().sort("time",1)
    for message in messages:
        chat_history.append({
            "role": "user",
            "content": message['question']
        })
        chat_history.append({
            "role": "assistant",
            "content": message['answer']
        })
    return chat_history

# 질문하기
@app.post("/api/ask")
async def ask_tax(query: QueryInput):
    result = tax_chain.invoke({"question": query.question})
    timestamp = datetime.datetime.now()
    collection.insert_one({
        "question": query.question,
        "answer": result,
        "time": timestamp
    })
    return {"response": result}

# 키워드뽑기
@app.get("/api/key")
async def get_keyword():
    try:
        messages = [serialize_message(doc) for doc in collection.find().sort("time", 1)]
        key = get_key(messages)
        key_list = [{"keyword": kw} for kw in key] if key else []
        if key_list:
            result = key_collection.insert_many(key_list)
        return key


    except Exception as e:
        import traceback
        print("💥 예외 발생:", traceback.format_exc())
        return []