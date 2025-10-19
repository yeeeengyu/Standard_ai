FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt /app/

RUN pip install --upgrade pip && \
    pip install -r requirements.txt

COPY . /app

RUN pip install langchain==0.3.23
RUN pip install langchain_openai==0.3.14
RUN pip install langchain_community==0.3.23
RUN pip install langchain_core==0.3.23
RUN pip install faiss-cpu
RUN pip install tf-keras
RUN pip install --no-cache-dir keybert

EXPOSE 8000 

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
