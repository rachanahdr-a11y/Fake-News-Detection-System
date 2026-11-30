import re
import pickle
import nltk
import numpy as np

from pathlib import Path
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Download NLTK stopwords
nltk.download('stopwords', quiet=True)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "fake_news_lstm.keras"
TOKENIZER_PATH = BASE_DIR / "models" / "fake_news_tokenizer.pkl"

# Load LSTM model and tokenizer
model = load_model(MODEL_PATH)

with open(TOKENIZER_PATH, "rb") as file:
    tokenizer = pickle.load(file)

stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

# Clean news text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    words = text.split()

    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words and len(word) > 2
    ]

    return ' '.join(words)

# Predict news
def predict_news_lstm(news_text):
    cleaned_text = clean_text(news_text)

    sequences = tokenizer.texts_to_sequences([cleaned_text])

    padded = pad_sequences(
        sequences,
        maxlen=300,
        padding='post',
        truncating='post'
    )

    prediction = model.predict(padded, verbose=0)[0][0]

    if prediction >= 0.5:
        return "Real News"
    else:
        return "Fake News"

# Main program
if __name__ == "__main__":
    print("===== LSTM FAKE NEWS DETECTION SYSTEM =====")

    news_text = input("Enter News Headline and Article Text: ")

    result = predict_news_lstm(news_text)

    print("\nPredicted Result:", result)