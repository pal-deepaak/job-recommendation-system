import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def build_tfidf_matrix(job_profiles):
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1,2)
    )

    tfidx_matrix = vectorizer.fit_transform(job_profiles)
    return vectorizer,tfidx_matrix



def reccomend_jobs(user_profile, df, vectorizer, tfidx_matrix, top_n=5):
    df = df.reset_index(drop=True)
    user_vector = vectorizer.transform([user_profile])
    similarity_score = cosine_similarity(user_vector, tfidx_matrix).ravel()
    top_indices = similarity_score.argsort()[::-1][:top_n].tolist()
    result = df.iloc[top_indices].copy()
    result['similarity_score'] = similarity_score[top_indices]
    return result[['job_title', 'similarity_score']]
