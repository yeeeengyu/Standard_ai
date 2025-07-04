import openai
import json
import os
from datetime import date
import re
from .invRecom_rag import build_rag_system

client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY")) 

# RAG 시스템 미리 빌드
rag = build_rag_system()

def invest(interestRate: float, startDate: date, endDate: date, principalGuarantee: str) -> dict:
    # 사용자 조건 기반 RAG 질의
    query = f"{interestRate}% 수익률, {startDate}부터 {endDate}까지, 원금보장 {principalGuarantee} 상품 추천"
    context = rag.run(query)

    print(f"🧾 RAG context:\n{context}")

    prompt = f"""
        너는 투자 추천 봇이다.
        아래는 은행 상품에 대한 실제 설명이다. 참고해서 현실 기반 추천을 해라.
        ----
        {context}
        ----

        사용자의 정보는 다음과 같다.
        수익률: {interestRate}%
        투자기간: {startDate} ~ {endDate}
        원금 보장 여부: {principalGuarantee}

        중요도:
        수익률 : 50%
        투자 기간 : 40%
        원금보장여부 : 10%

        출력은 아래 JSON 형식으로만 해라. 포맷 틀리지 마.
        RAG한 내용을 기반으로 정보를 제공해. 링크도 RAG 문서에 걸어뒀으니 그걸 참고해서 넣어
        혹시 수익률이 RAG문서에 비해 너무 높으면, 무시하고 가장 높은 이율을 가진 상품을 걸어줘

        추천하는 상품은 반드시 context에서 나온 실제 상품이어야 하며, context 내 링크를 그대로 써서 출력하라.
        ** 해당 상품에 대한 링크는 반드시 출력에 넣을 수 있도록 한다 **

        주식은 너가 쓰고 싶은대로 써봐. 하지만 형식은 지켜야 해.
        [
            {{
                "deposit_reason": "예금을 추천하는 이유를 150자 이상으로 서술",
                "deposit_keyword": "예금을 추천하는 사람들을 위해 키워드를 3개 서술",
                "deposit_link": "추천하는 예금 상품이 있다면, 그 상품의 링크를 서술",
                "savings_reason": "적금을 추천하는 이유를 150자 이상으로 서술",
                "savings_keyword": "적금을 추천하는 사람들을 위해 키워드를 3개 서술",
                "savings_link": "추천하는 적금 상품이 있다면, 그 상품의 링크를 서술",
                "fund_reason": "펀드를 추천하는 이유를 150자 이상으로 서술",
                "fund_keyword": "펀드를 추천하는 사람들을 위해 키워드를 3개 서술",
                "fund_link": "추천하는 펀드 상품이 있다면, 그 상품의 링크를 서술"
                "stock_reason": "주식을 추천하는 이유를 150자 이상으로 서술",
                "stock_keyword": "주식을 추천하는 사람들을 위해 키워드를 3개 서술",
                "stock_link": "추천하는 주식 상품이 있다면, 그 주식의 링크를 서술"
            }}
        ]   
        하나 이상은 반드시 추천해라.
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=1.0,
        messages=[
            {"role": "system", "content": "넌 오직 JSON만 출력하는 투자 추천 봇이다. JSON 외 텍스트는 절대 쓰지 마라."},
            {"role": "user", "content": prompt}
        ]
    )

    raw_text = response.choices[0].message.content.strip()
    try:
        json_match = re.search(r'\[\s*{.*?}\s*]', raw_text, re.DOTALL)
        if not json_match:
            raise ValueError("응답에서 JSON 블록을 찾을 수 없음.")
        json_str = json_match.group(0)
        result = json.loads(json_str)
    except Exception as e:
        raise ValueError(f"JSON 파싱 실패: {e}\n원본:\n{raw_text}")

    return result