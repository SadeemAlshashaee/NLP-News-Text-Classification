# News Topic Classification Using Natural Language Processing

An NLP course project at Imam Abdulrahman bin Faisal University comparing traditional text classification with pretrained sentence representations on the AG News dataset.

## Project Overview

The system accepts a news headline or short news text and predicts one of four topics: **World, Sports, Business, or Science & Technology**.

The investigation compares two approaches to determine which performs better on short news texts with limited contextual information:

- **Traditional:** TF-IDF with Logistic Regression.
- **Pretrained:** Sentence Transformer (`all-MiniLM-L6-v2`) embeddings with Logistic Regression.

## Dataset and Preprocessing

The [AG News dataset](https://huggingface.co/datasets/fancyzhx/ag_news) contains 127,600 labelled news texts. After text normalization, duplicate and conflicting-label removal, and overlap checks, the data is divided as follows:

| Partition | Samples |
| --- | ---: |
| Training | 101,898 |
| Development | 17,982 |
| Test | 7,600 |
| Total | 127,480 |

A stratified training/development split and random seed of 42 are used. Both approaches are evaluated on the same held-out test set. The short-text subset contains 2,168 test examples of 32 words or fewer, based on the first quartile of training text lengths.

## Methodology

### Method 1: TF-IDF + Logistic Regression

TF-IDF converts normalized news texts into sparse numerical features. Logistic Regression classifies the resulting vectors. Unigram and bigram configurations and regularization values are compared on the development set. The selected configuration uses unigrams and bigrams with C = 2.0.

### Method 2: Sentence Transformer + Logistic Regression

The pretrained `all-MiniLM-L6-v2` model generates 384-dimensional sentence embeddings. A Logistic Regression classifier is trained on these representations, with C = 2.0 selected using development results. The sentence encoder is not fine-tuned.

## Results

| Evaluation metric | Traditional | Pretrained |
| --- | ---: | ---: |
| Overall accuracy | **91.70%** | 89.53% |
| Overall macro F1 | **91.69%** | 89.51% |
| Short-text accuracy | **89.99%** | 86.95% |
| Short-text macro F1 | **89.74%** | 86.62% |

The traditional approach outperformed the pretrained approach on both the full test set and the short-text subset under the selected experimental settings. Error analysis highlights the difficulty of classifying texts with limited context and overlapping topic vocabulary, particularly Business and Science & Technology. These findings are specific to the evaluated dataset and models.

## Getting Started

The notebook was developed in Google Colab. A GPU runtime is recommended for generating sentence embeddings.

1. Clone or download this repository.
2. Open `NLP_Project.ipynb` in Google Colab or Jupyter.
3. Install the required libraries before running the imports:

   ```bash
   pip install pandas numpy matplotlib scikit-learn datasets sentence-transformers joblib
   ```

4. Run the notebook cells in order. The dataset and pretrained encoder are downloaded automatically; internet access is required for the initial downloads.
5. Navigate to the **Try It** section to classify new news texts using both trained models.

### Recorded Library Versions

| Library | Version |
| --- | --- |
| pandas | 2.2.3 |
| numpy | 2.4.6 |
| scikit-learn | 1.6.1 |
| matplotlib | 3.10.0 |
| datasets | 4.8.5 |
| sentence-transformers | 5.7.0 |

## Notebook Structure

- **Setup:** Dependencies and configuration.
- **Data:** Dataset loading, exploration, preprocessing and splitting.
- **Method 1:** Traditional model training, tuning and evaluation.
- **Method 2:** Pretrained embeddings, classifier training and evaluation.
- **Results:** Performance comparison and error analysis.
- **Try It:** Six labelled demonstration examples, interactive predictions and input validation.
- **Sources:** References and acknowledgements.

## Example Prediction

**Input:** `Apple announces new artificial intelligence chip`

| Model | Predicted topic |
| --- | --- |
| Traditional | Science & Technology |
| Pretrained | Science & Technology |

The six labelled demonstration examples are evaluated separately from the official test metrics. The prediction function uses trained models without retraining and handles invalid or empty input.

## Generated Artifacts

Running the notebook creates a `models/` directory containing trained classifiers and traditional evaluation outputs:

- `traditional_tfidf_logreg.joblib`
- `sentence_transformer_logreg.joblib`
- `traditional_test_metrics.csv`
- `traditional_dev_search.csv`
- `traditional_test_errors.csv`

The pretrained classifier requires the corresponding Sentence Transformer encoder to generate embeddings during inference.

## Team

- Alia
- Sara
- Sadeem

## References and Acknowledgements

- [AG News dataset](https://huggingface.co/datasets/fancyzhx/ag_news)
- [all-MiniLM-L6-v2 pretrained model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [Sentence Transformers documentation](https://www.sbert.net/)
- [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://doi.org/10.18653/v1/D19-1410)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [Hugging Face Datasets documentation](https://huggingface.co/docs/datasets/)

Additional academic references are provided in the project report. AI assistance was used for code explanation, debugging support, and writing guidance.
