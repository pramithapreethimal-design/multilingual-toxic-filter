# 🛡️ Multilingual Toxic Comment Detector

A Streamlit web application that detects toxic comments using a Machine Learning pipeline combining Naive Bayes, TF-IDF Word vectors, and Character N-grams.

## 🏗️ Project Architecture

The application processes user input through the following ML pipeline:

```text
User Comment
      │
      ▼
Word TF-IDF
      │
      ▼
Character TF-IDF
      │
      ▼
Feature Combination (hstack)
      │
      ▼
Multinomial Naive Bayes
      │
      ▼
Prediction
      │
      ├── Toxic Probability
      ├── Safe Probability
      ├── Confidence Score
      └── Dashboard Display