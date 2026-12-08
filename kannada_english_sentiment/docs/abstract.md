# Abstract

**Title:** Kannada-English Code-Mixed Sentiment Analysis Using Natural Language Processing

**Domain:** Natural Language Processing, Machine Learning, Web Application

**Problem:** Sentiment analysis of Indian languages is challenging due to linguistic diversity, code-switching, and transliteration variations. Kannada-English code-mixed text—common in social media—combines Kannada script, Romanized Kannada, and English within a single sentence. Existing sentiment models are primarily trained on monolingual English data and do not generalize well to this code-mixed setting.

**Objective:** To develop an NLP-based system that accepts Kannada, English, and Kannada-English code-mixed sentences and classifies them into three sentiment categories: Positive, Negative, and Neutral.

**Methodology:** The system uses TF-IDF feature extraction at both word level (unigrams and bigrams) and character level (character n-grams 2–5) to handle Kannada transliteration and spelling variations. Three classical machine learning models are compared: Logistic Regression, Multinomial Naive Bayes, and Linear Support Vector Machine. Models are trained using scikit-learn pipelines to prevent data leakage, with stratified 80:20 train/test splitting (random_state=42). The best model is selected using validation macro F1-score and saved with Joblib. Preprocessing includes Unicode normalization, URL/HTML removal, emoji preservation, repeated character normalization, and negation-word preservation (not, illa, beda, chennagilla).

**Implementation:** The frontend is built with Streamlit (dark theme, blue/purple accents) with pages for live analysis, batch CSV/TSV analysis, model performance, and project documentation. The backend uses Python 3.11+, scikit-learn, pandas, and numpy. All processing is CPU-only with no paid APIs or external LLM dependency.

**Outcome:** A functional, deployable sentiment analysis dashboard with real-time predictions, confidence scores, probability charts, batch processing, and downloadable results. The system supports Kannada Unicode, Romanized Kannada, and English input, making it suitable for analyzing social media and customer feedback from Karnataka, India.