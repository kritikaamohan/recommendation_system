# Content Recommendation System (TensorFlow + Embeddings)

A recommendation system for streaming content that explores multiple
approaches — a simple similarity baseline, a neural embedding model, and an
interactive recommender — while diagnosing and fixing a real overfitting
problem along the way.

## Overview

This project started from a standard "TensorFlow recommendation system"
tutorial, but was extended with genuine experimentation: diagnosing why the
original neural approach overfit, building a simpler baseline to compare
against, and iterating on the model architecture until it actually
generalized.

## Key Finding: Overfitting Diagnosis

The original approach trained an embedding model to predict a title's own
`Content_ID` from features derived from that same ID — effectively asking the
model to memorize row numbers rather than learn patterns. This was diagnosed
using a validation split and fixed by removing the identifier from the
predictive inputs.

| Version | Val Accuracy | Result |
|---|---|---|
| Original (predicts Content_ID) | ~16% | Pure memorization, no generalization |
| Added viewership feature, kept Content_ID | ~76% → decaying | Still overfit via ID shortcut |
| **Final: Content_ID removed, early stopping** | **~75%, stable** | Generalizes correctly |

## Approaches Implemented

1. **Cosine similarity baseline** — no training required; recommends based
   on matching language, content type, and normalized viewership.
2. **Neural embedding model** — learns embeddings for language and
   viewership tier to predict content type, with early stopping to prevent
   overfitting.
3. **Interactive recommender** — takes user input for a title (or falls back
   to searching by language/content type if the title isn't found) and
   returns ranked recommendations.

## Project Structure
```bash
content-recommendation-system/
├── netflix_content.csv  #dataset available on kaggle
├── recommendation_system.ipynb # Full notebook: data prep, models, experiments
├── requirements.txt
└── README.md
```
## Setup

```bash
pip install -r requirements.txt
```

## Usage

Open the notebook and run cells in order:

1. Load and clean the dataset (handles comma-formatted viewership numbers)
2. Run the baseline cosine-similarity recommender
3. Train the neural embedding model
4. Run the interactive recommender:

```python
recommend_interactive()
```

Example:
Enter a movie/show title: Wednesday
Found: Wednesday: Season 1 (English, Show)

Recommend based on [1] Language [2] Content Type [3] Both: 3

Top 5 recommendations:
Title Language Indicator Content Type Hours Viewed
ONE PIECE: Season 1 English Show 541900000
You: Season 4 English Show 440600000

If a title isn't found, the system offers to search by language or content
type instead.

## Tech Stack

- Python
- TensorFlow / Keras (embedding layers)
- pandas, NumPy
- scikit-learn (cosine similarity)

## Lessons Learned

- Validation splits are essential — training accuracy alone can be
  dangerously misleading, especially with high-cardinality ID-like features.
- A simple baseline is a valuable sanity check before reaching for deep
  learning; it also gives a fair benchmark to measure real improvement
  against.
- Feature selection (what *not* to feed the model) matters as much as
  architecture — including a near-unique identifier as an input made
  memorization trivial.
