# Presentation Outline (10 Slides)

**Slide 1: Title**
- Project Title: Kannada-English Code-Mixed Sentiment Analysis Using NLP
- Student Name, Branch: Artificial Intelligence and Data Science, 7th Semester
- College / Department

**Slide 2: Introduction**
- What is sentiment analysis?
- Importance for Indian languages
- Challenge: code-mixed Kannada-English text

**Slide 3: Problem Statement**
- Existing models are monolingual (English)
- Kannada-English code-mixed text is common in social media
- Need for a system supporting Kannada script, Romanized Kannada, and English

**Slide 4: Objectives**
- Classify into Positive / Negative / Neutral
- Support Unicode Kannada, Romanized Kannada, English
- Compare TF-IDF features and ML models
- Build Streamlit dashboard

**Slide 5: Literature Survey**
- DravidianCodeMix dataset
- KanCMD dataset
- Related research papers on code-mixed sentiment analysis

**Slide 6: Methodology**
- Dataset collection and preprocessing
- TF-IDF: word-level (unigrams+bigrams) + character-level (n-grams)
- Models: Logistic Regression, Naive Bayes, Linear SVM
- Stratified 80:20 split, validation macro F1 selection

**Slide 7: System Architecture**
- Data flow: Input → Preprocessing → TF-IDF → Model → Prediction
- Streamlit frontend pages
- Joblib model storage

**Slide 8: Implementation**
- Python 3.11, scikit-learn, pandas, Streamlit
- Preprocessing steps (Unicode, emoji, negation preservation)
- CPU-only, zero-cost, no API keys

**Slide 9: Results**
- Model comparison table
- Accuracy and F1-score charts
- Confusion matrix
- Example predictions

**Slide 10: Conclusion & Future Scope**
- Summary of achievements
- Limitations
- Future work: transformer models, more languages, REST API deployment