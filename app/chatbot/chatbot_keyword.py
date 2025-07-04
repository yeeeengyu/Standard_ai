import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)

from keybert import KeyBERT 
from sentence_transformers import SentenceTransformer
import re
import logging

# 로깅 설정
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def get_key(messages):
    try:
        if not messages:
            logger.error("messages 리스트가 비었음")
            return []

        texts = [remove_josa(message.get("question", "")) for message in messages]
        logger.info(f"Normalized texts: {texts}")

        if not any(texts):
            logger.error("정규화된 텍스트가 모두 비었음")
            return []

        candidates = ['교육', '복지문화', '일자리', '주거', '참여권리']
        logger.info(f"Candidates: {candidates}")

        korean_stopwords = [
            "그", "이", "저", "것", "수", "등", "들", "및", "중", "또한", "에서", "으로", "로", 
            "과", "와", "에", "의", "는", "은", "가", "이", "를", "을", "하여", "하고", "하는", 
            "하다", "되다", "되어", "되며", "되었다", "된", "있는", "없다", "있다", "있어", 
            "없어", "같은", "그리고", "그러나", "하지만", "또는", "혹은", "더", "또", "만",
            "아주", "매우", "너무", "좀", "그냥", "자신", "자기", "우리", "너희", "너", "나",
            "내", "제", "그녀", "그들", "얼마", "얼마나", "정도", "받으면", "받아", "좋을까",
            "어떻게", "이걸로", "내일", "하면", "해야할까", "알려줄래", "어떡하면", "차이를",
            "이러면", "내가", "데에", "위한", "좋아"
        ]

        model = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS")
        kw_model = KeyBERT(model)

        keyword = kw_model.extract_keywords(
            texts,
            keyphrase_ngram_range=(1, 1),
            stop_words=korean_stopwords,
            seed_keywords=candidates,
            use_mmr=True,
            diversity=0.3,
            top_n=10
        )
        logger.info(f"Raw KeyBERT output: {keyword}")

        key = [kw for sublist in keyword for (kw, _) in sublist if kw]
        logger.info(f"Extracted keywords: {key}")

        filtered_key = [kw for kw in key if any(cand in kw for cand in candidates)]
        logger.info(f"Filtered keywords: {filtered_key}")

        return filtered_key

    except Exception as e:
        logger.error(f"에러 발생: {str(e)}")
        return []

def remove_josa(text):
    pattern = r'(\w+)(을|를|이|가|은|는|랑|같|에게|에서|와|과|좀)\b'
    if isinstance(text, str):
        return re.sub(pattern, r'\1', text)
    return text

from bson import ObjectId

def serialize_message(doc):
    return {
        "question": doc.get("question", ""),
        "time": doc.get("time", ""),
        "_id": str(doc.get("_id", ""))
    }