# Architecture

## System Architecture (Mermaid)

```mermaid
graph TD
    User[User] --> UI[Streamlit Web UI]
    UI --> Home[Home Page]
    UI --> Live[Live Sentiment Analysis]
    UI --> Batch[Batch Sentiment Analysis]
    UI --> Perf[Model Performance]
    UI --> About[About Project]

    Live --> Input[Text Input]
    Input --> Prep[Preprocessing Module]
    Prep --> TFIDF[TF-IDF Feature Extraction]
    TFIDF --> Model[Best ML Model joblib]
    Model --> Pred[Sentiment Prediction]
    Pred --> Conf[Confidence / Probabilities]
    Conf --> UI

    Batch --> Upload[CSV/TSV Upload]
    Upload --> ColSelect[Select Text Column]
    ColSelect --> BatchPrep[Batch Preprocessing]
    BatchPrep --> BatchModel[Model Prediction]
    BatchModel --> Dist[Sentiment Distribution Chart]
    Dist --> Download[Download Results CSV]

    Train[Training Pipeline] --> LoadDS[Load Dataset]
    LoadDS --> Split[Stratified 80:20 Split]
    Split --> Fit[Fit TF-IDF on Train Only]
    Fit --> LR[Logistic Regression]
    Fit --> NB[Multinomial Naive Bayes]
    Fit --> SVM[Linear SVM]
    LR --> Eval[Evaluate Macro F1]
    NB --> Eval
    SVM --> Eval
    Eval --> Best[Select Best Model]
    Best --> Save[Save joblib Model]
    Save --> Metrics[Save Metrics JSON]
    Save --> Graphs[Save Graphs PNG]
```

## Data Preprocessing Pipeline (Mermaid)

```mermaid
flowchart TD
    RawText[Raw Input Text] --> Norm[Unicode NFC Normalization]
    Norm --> Unescape[HTML Unescape & Tag Removal]
    Unescape --> URL[URL Removal]
    URL --> Email[Email Removal]
    Email --> Emoji[Emoji Padding / Preservation]
    Emoji --> Lower[English Lowercase Conversion]
    Lower --> Punct[Punctuation Separation]
    Punct --> Repeated[Repeated Character Normalization]
    Repeated --> WS[Whitespace Normalization]
    WS --> Stop[Optional Stopword Removal - Negations Preserved]
    Stop --> Clean[Preprocessed Text]
    Clean --> TFIDF[TF-IDF Vectorization]
```

## Model Training Workflow (Mermaid)

```mermaid
flowchart TD
    Start([Start]) --> Load[Load Dataset data/processed/train_normalized.csv]
    Load --> Split[Stratified Train/Test Split 80:20, random_state=42]
    Split --> TFIDFFit[Fit TF-IDF on Training Data Only]
    TFIDFFit --> LR[Train Logistic Regression]
    TFIDFFit --> NB[Train Multinomial Naive Bayes]
    TFIDFFit --> SVM[Train Linear SVM]
    LR --> PredLR[Predict on Test Set]
    NB --> PredNB[Predict on Test Set]
    SVM --> PredSVM[Predict on Test Set]
    PredLR --> MetricsLR[Compute Accuracy, F1, Precision, Recall]
    PredNB --> MetricsNB[Compute Accuracy, F1, Precision, Recall]
    PredSVM --> MetricsSVM[Compute Accuracy, F1, Precision, Recall]
    MetricsLR --> Compare[Compare Macro F1-Score]
    MetricsNB --> Compare
    MetricsSVM --> Compare
    Compare --> Best[Select Best Model by Validation Macro F1]
    Best --> Save[Save Model with Joblib]
    Save --> Graphs[Generate and Save Graphs]
    Save --> MetricsJSON[Save metrics.json]
    Graphs --> End([End])
    MetricsJSON --> End
```

## Sentiment Prediction Workflow (Mermaid)

```mermaid
flowchart TD
    Start([User Enters Text]) --> LoadModel[Load best_model.joblib]
    LoadModel --> Prep[Preprocess Text]
    Prep --> Vectorize[TF-IDF Transform]
    Vectorize --> Predict[Model Prediction]
    Predict --> HasProba{Supports predict_proba?}
    HasProba -->|Yes| Proba[Compute Confidence & Probabilities]
    HasProba -->|No| NoProba[Prediction Only - No Confidence]
    Proba --> Chart[Display Probability Chart]
    NoProba --> Chart
    Chart --> Result[Show Sentiment + Confidence]
    Result --> End([End])
```

## Use Case Diagram (Mermaid)

```mermaid
graph TD
    Actor((User)) --> UC1[Analyze Single Sentence]
    Actor --> UC2[Analyze Batch File]
    Actor --> UC3[View Model Performance]
    Actor --> UC4[View Project Info]

    UC1 --> UC1a[Enter Text]
    UC1a --> UC1b[Click Analyze]
    UC1b --> UC1c[View Sentiment & Confidence]

    UC2 --> UC2a[Upload CSV/TSV]
    UC2a --> UC2b[Select Text Column]
    UC2b --> UC2c[View Predictions]
    UC2c --> UC2d[Download Results]

    UC3 --> UC3a[View Comparison Table]
    UC3a --> UC3b[View Charts & Confusion Matrix]