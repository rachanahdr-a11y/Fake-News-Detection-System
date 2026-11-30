# 📰 Fake and Real News Detection System Using Machine Learning and NLP

## 1. Project Overview

The Fake and Real News Detection System is a Machine Learning and Natural Language Processing (NLP) based application that identifies whether a given news headline or article is Fake News or Real News.

The system uses text preprocessing, TF-IDF feature extraction, and a Random Forest classification algorithm to analyze news content and generate predictions.

The application is developed using Python and Streamlit, providing a simple and interactive user interface.

## 2. Objectives

- Identify fake and real news articles automatically.
- Apply Natural Language Processing techniques to process news text.
- Train a Machine Learning model to classify news.
- Display prediction results with confidence percentages.
- Help users become more aware of misinformation.

## 3. Features

- Enter a news headline.
- Enter a complete news article.
- Detect Fake News and Real News.
- Display model confidence percentage.
- Display Fake News and Real News probabilities.
- Text preprocessing using NLP.
- TF-IDF feature extraction.
- Random Forest classification.
- Confusion matrix visualization.
- Interactive Streamlit web application.

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Dataset handling |
| NumPy | Numerical operations |
| NLTK | Natural Language Processing |
| Scikit-learn | Machine Learning |
| TF-IDF | Text feature extraction |
| Random Forest | Classification algorithm |
| Matplotlib | Data visualization |
| Seaborn | Confusion matrix visualization |
| Streamlit | Web application |
| Joblib | Model serialization |

## 5. Project Structure

```text
Fake_News_Detection/
│
├── dataset/
│   ├── Fake.csv
│   ├── True.csv
│   └── Indian_News.csv
│
├── models/
│   ├── fake_news_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── app/
│   └── predict_news.py
│
├── notebooks/
│   └── Fake_News_Detection.ipynb
│
├── news_app.py
│
└── README.md
```

## 6. Dataset Description

The project uses three datasets:

- **Fake.csv:** Contains fake news articles.
- **True.csv:** Contains real news articles.
- **Indian_News.csv:** Contains sample Indian news records for additional testing.

**Combined Dataset:**
- Total records: 44,908
- Fake News label: 0
- Real News label: 1

## 7. Methodology

The project follows these steps:

1. **Data Collection:** Load fake and real news datasets.
2. **Data Preprocessing:** Remove missing values and duplicate records.
3. **Text Cleaning:** Convert text into lowercase, remove punctuation and stopwords, and apply stemming.
4. **Feature Extraction:** Convert text into numerical features using TF-IDF.
5. **Model Training:** Train the Random Forest classifier.
6. **Model Evaluation:** Evaluate using accuracy, precision, recall, F1-score, and confusion matrix.
7. **Prediction:** Predict whether user-provided news is Fake or Real.
8. **Visualization:** Display model evaluation results.

## 8. Machine Learning Algorithm

### Random Forest Classifier

The Random Forest algorithm is used to classify news articles into two categories:

- 0 – Fake News
- 1 – Real News

**Model Configuration:**

- Number of estimators: 100
- Random state: 42
- TF-IDF maximum features: 5,000
- Training/testing ratio: 80:20

## 9. Model Performance

The improved Random Forest model achieved the following results on the random test dataset.

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 99.82% |
| Test Samples | 8,982 |
| Correct Predictions | 8,966 |
| Incorrect Predictions | 16 |

### Confusion Matrix

| Actual / Predicted | Fake News | Real News |
|---|---:|---:|
| Fake News | 4,690 | 7 |
| Real News | 9 | 4,276 |

**Note:** These results represent performance on the project's random test split. They do not guarantee the same accuracy on unfamiliar news sources or different topics.

## 10. Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/rachanahdr-a11y/Fake_News_Detection.git
```

### Step 2: Navigate to the Project Folder

```bash
cd Fake_News_Detection
```

### Step 3: Install Required Libraries

```bash
pip install pandas numpy scikit-learn nltk matplotlib seaborn streamlit joblib
```

### Step 4: Download NLTK Stopwords

```python
import nltk
nltk.download('stopwords')
```

### Step 5: Run the Streamlit Application

```bash
streamlit run news_app.py
```

### Step 6: Use the Application

1. Open the application in your browser.
2. Enter a news headline.
3. Enter the full news article (optional).
4. Click the **Detect News** button.
5. View the prediction result and confidence percentage.

## 11. Application Output

The application displays:

- Fake News or Real News prediction.
- Model confidence percentage.
- Fake News probability.
- Real News probability.
- Warning when the provided news content is limited.

## 12. Future Enhancements

- Integrate advanced NLP models such as LSTM and BERT.
- Support multiple Indian languages.
- Develop a browser extension.
- Integrate social media platforms.
- Improve detection across different news sources.

## 13. Disclaimer

This application predicts news classifications based on patterns learned from its training dataset. It does not independently verify the factual accuracy of news articles. Predictions should not be treated as definitive fact-checking results.

## 14. Project Information

**Project Title:** Fake and Real News Detection System Using Machine Learning and NLP

**Programming Language:** Python

**Domain:** Machine Learning and Natural Language Processing

**Application Framework:** Streamlit

**Main Algorithm:** Random Forest Classifier

---

⭐ If you find this project useful, consider giving the repository a star on GitHub.

## GitHub Repository

https://github.com/rachanahdr-a11y/Fake_News_Detection