FROM python:3.11-slim

WORKDIR /app

COPY requirements-core.txt /app/

RUN pip install --upgrade pip && \
    pip install -r requirements-core.txt

COPY . /app

RUN pip install langchain
RUN pip install langchain_openai
RUN pip install langchain_community
RUN pip install faiss-cpu
RUN pip install tf-keras
RUN pip install --no-cache-dir keybert

EXPOSE 8000 

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
