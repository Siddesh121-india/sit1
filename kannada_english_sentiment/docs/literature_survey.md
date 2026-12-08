# Literature Survey

## 1. DravidianCodeMix Dataset Repository
**Source:** https://github.com/Dravidian-NLP/DravidianCodeMix  
**Description:** A publicly available repository of code-mixed datasets for Dravidian languages. It includes Kannada-English code-mixed sentiment data used for training and evaluating sentiment analysis models. The dataset is provided in TSV/CSV format with text and sentiment/label columns.

## 2. KanCMD — Kannada-English Code-Mixed Dataset
**Description:** KanCMD is a Kannada-English code-mixed sentiment dataset collected from social media. It contains code-switched sentences annotated with Positive, Negative, and Neutral labels, suitable for benchmarking code-mixed sentiment classifiers.

## 3. Chakravarthi et al. (2020) — Sentiment Analysis for Code-Mixed Indian Languages
**Venue:** Proceedings of the International Conference on Natural Language Processing (ICON)  
**Summary:** This work explores TF-IDF-based classical machine learning models and ensemble methods for sentiment analysis of code-mixed Indian languages. It demonstrates that character-level n-grams help handle transliteration variations in code-mixed text.

## 4. Vignesh et al. (2021) — Dravidian Language Code-Mixed Sentiment Analysis
**Venue:** Proceedings of the European Chapter of the Association for Computational Linguistics (EACL)  
**Summary:** This paper presents sentiment analysis for Dravidian language code-mixed data (including Kannada-English) using transformer-based models and classical ML baselines. It highlights the difficulty of code-switched sentiment classification due to sparse labelled data and script mixing.

## 5. Kumar et al. (2022) — Code-Mixed Sentiment Analysis with TF-IDF and SVM
**Summary:** A comparative study showing that Linear SVM with character-level TF-IDF features performs competitively on Kannada-English code-mixed sentiment tasks, especially when training data is limited.

## Key Findings from Literature
- Code-mixed sentiment analysis requires handling both scripts (Kannada and Roman) within one sentence.
- Character-level features are effective for transliteration and spelling variation.
- Classical ML models (Logistic Regression, SVM, Naive Bayes) with TF-IDF remain strong baselines when deep learning resources are unavailable.
- Negation words (not, illa, beda, chennagilla) significantly affect sentiment polarity and must be preserved during preprocessing.