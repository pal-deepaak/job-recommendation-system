# Job Recommendation System using Machine Learning

## Overview
This project is a content-based job recommendation system that suggests relevant jobs based on user skills and job descriptions.

The system is designed to handle cold-start users using text similarity techniques.

---

## Problem Statement
Job descriptions are unstructured and vary widely in format, making it difficult to match candidates with relevant job roles.

---

## Approach
- Combined and cleaned multiple job datasets
- Preprocessed text using lowercasing, stopword removal, and lemmatization
- Converted job descriptions into numerical vectors using TF-IDF
- Ranked jobs based on cosine similarity with user profiles
- Applied similarity thresholding to filter weak matches

---

## Technologies Used
- Python
- Pandas, NumPy
- Scikit-learn
- NLP (TF-IDF, Cosine Similarity)

---

## How It Works
1. User provides skill-based profile text
2. Job descriptions are vectorized using TF-IDF
3. Cosine similarity is computed between user profile and jobs
4. Top-N most similar jobs are recommended

---

## Example Input
full stack developer software engineer 

## Example Output
Top recommended jobs with similarity scores.

---

## Limitations
- Recommendations are purely based on text similarity
- Does not learn from user feedback

---

## Future Improvements
- User feedback loop
- Semantic embeddings
- API deployment


