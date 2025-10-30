# data_preprocessing.py
import pandas as pd
import re
import numpy as np
import nltk
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text)
    text = text.lower()
    text = re.sub(r'http\S+|www.\S+', ' ', text)             # remove urls
    text = re.sub(r'[^a-z0-9\s]', ' ', text)               # remove special chars
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def preprocess(text):
    text = clean_text(text)
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in stop_words and t.isalpha()]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)

if __name__ == "__main__":
    df = pd.read_csv('data/raw/synthetic_feedback.csv')
    # Remove duplicates
    df.drop_duplicates(subset=['text'], inplace=True)
    # Handle missing
    df['text'].fillna('', inplace=True)
    # Preprocess
    df['clean_text'] = df['text'].apply(preprocess)
    # Optionally remove very short rows
    df = df[df['clean_text'].str.split().str.len() > 0]
    df.to_csv('data/cleaned/feedback_cleaned.csv', index=False)
    print("Cleaned dataset saved: data/cleaned/feedback_cleaned.csv  (rows: {})".format(len(df)))