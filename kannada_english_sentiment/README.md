# Kannada-English Code-Mixed Sentiment Analysis

An NLP-based system that classifies Kannada, English, and Kannada-English code-mixed sentences into **Positive**, **Negative**, and **Neutral** sentiment categories.

Built as a seventh-semester B.E. Artificial Intelligence and Data Science micro project.

## Project Structure

```
kannada_english_sentiment/
├── app.py                      # Streamlit web application
├── train.py                    # Model training pipeline
├── predict.py                  # Prediction module
├── download_dataset.py         # Dataset downloader
├── preprocessing.py            # NLP preprocessing
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── .gitignore                  # Git ignore rules
├── .streamlit/
│   └── config.toml             # Streamlit theme configuration
├── data/
│   ├── raw/                    # Raw downloaded dataset
│   └── processed/              # Processed/normalized dataset
├── models/                     # Saved joblib model
├── results/
│   ├── graphs/                 # Generated charts
│   └── metrics.json            # Training metrics
├── tests/
│   └── test_preprocessing.py   # Unit tests
└── docs/
    ├── abstract.md
    ├── literature_survey.md
    ├── project_report.md
    ├── presentation.md
    └── architecture.md
```

## Prerequisites

- macOS (Apple Silicon or Intel) / Linux
- Python 3.11+ (tested with Python 3.13 on Debian)
- No GPU required — CPU-only execution
- No paid APIs or API keys
- No external LLM dependency

## Installation (macOS)

Open Terminal and run:

```bash
# 1. Navigate to the project directory
cd /path/to/kannada_english_sentiment

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Download the dataset
python download_dataset.py

# 5. Train the models
python train.py

# 6. Launch the Streamlit app
python -m streamlit run app.py
```

The app will open at: **http://localhost:8501**

## Usage

1. **Home** — Project overview, dataset statistics, supported languages.
2. **Live Sentiment Analysis** — Enter a single sentence and get instant prediction with confidence.
3. **Batch Sentiment Analysis** — Upload a CSV/TSV file, select the text column, analyze multiple sentences, download results.
4. **Model Performance** — View model comparison, accuracy/F1 charts, confusion matrix, classification report.
5. **About Project** — Problem statement, objectives, literature survey, methodology, architecture, limitations, future scope, references.

## Example Sentences

- `Movie tumba chennagide!` → Positive
- `Ee product tumba worst ide.` → Negative
- `Naanu tomorrow college ge hogtini.` → Neutral
- `ನನಗೆ ಈ movie ತುಂಬಾ ಇಷ್ಟ ಆಯ್ತು.` → Positive
- `Service chennagilla, waste of money.` → Negative
- `The movie was not good.` → Negative

## Dataset

The system downloads the Kannada-English code-mixed sentiment dataset from:
https://github.com/Dravidian-NLP/DravidianCodeMix

If automatic download fails, place the CSV/TSV file manually in `data/raw/` and re-run `download_dataset.py`.

## Preprocessing

- Unicode normalization (NFC)
- URL and HTML tag removal
- Whitespace normalization
- English lowercase conversion (Kannada preserved)
- Emoji handling (kept as tokens)
- Repeated character normalization
- Negation preservation: `not`, `illa`, `beda`, `chennagilla`

## Models Compared

1. Logistic Regression
2. Multinomial Naive Bayes
3. Linear Support Vector Machine

Features: word-level TF-IDF (unigrams+bigrams), character-level TF-IDF (n-grams 2-5), combined word+character.

Best model selected by validation macro F1-score and saved with Joblib.

## Running Tests

```bash
source .venv/bin/activate
pytest tests/
```

## License

Academic micro project. Dataset licensing follows the DravidianCodeMix repository.