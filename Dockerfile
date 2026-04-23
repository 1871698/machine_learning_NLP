FROM python:3.8-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir numpy pandas scikit-learn
CMD ["python", "train_imdb_sentiment.py"]