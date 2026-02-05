import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):

    if not isinstance(text,str):
        return ""
    
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ',text)
    text = re.sub(r'\s+', ' ',text).strip()

    words = text.split()
    clean_words = []

    for word in words:
        if word not in stop_words:
            lemma = lemmatizer.lemmatize(word)
            clean_words.append(lemma)

    return " ".join(clean_words)

def limit_text_length(text, max_words=300):
    words = text.split()
    return " ".join(words[:max_words])
