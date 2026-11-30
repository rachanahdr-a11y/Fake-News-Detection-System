
import re
import joblib
import nltk
from pathlib import Path
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download NLTK stopwords
nltk.download('stopwords', quiet=True)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "fake_news_model.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "tfidf_vectorizer.pkl"

# Load trained model and vectorizer
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()


# Text cleaning function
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


# Detailed news prediction function
def predict_news_details(news_text):

    if not news_text or not news_text.strip():
        raise ValueError("Please enter news text.")

    cleaned_text = clean_text(news_text)

    if not cleaned_text.strip():
        raise ValueError("Please enter meaningful news text.")

    features = vectorizer.transform([cleaned_text])

    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]

    # Get probabilities using actual model class labels
    class_probabilities = dict(zip(model.classes_, probabilities))

    fake_probability = float(class_probabilities[0]) * 100
    real_probability = float(class_probabilities[1]) * 100

    if prediction == 0:
        result = "Fake News"
        confidence = fake_probability
    else:
        result = "Real News"
        confidence = real_probability

    return {
        "prediction": result,
        "confidence": round(confidence, 2),
        "fake_probability": round(fake_probability, 2),
        "real_probability": round(real_probability, 2)
    }


# Original prediction function (kept for compatibility)
def predict_news(news_text):
    return predict_news_details(news_text)["prediction"]


# Main program
if __name__ == "__main__":

    print("===== FAKE NEWS DETECTION SYSTEM =====")

    news_text = input("Enter News Headline and Article Text: ")

    result = predict_news_details(news_text)

    print("\nPrediction:", result["prediction"])
    print("Confidence:", result["confidence"], "%")
    print("Fake Probability:", result["fake_probability"], "%")
    print("Real Probability:", result["real_probability"], "%")
