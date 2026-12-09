# Fake Job Posting Detection System

An end-to-end machine learning application that uses Natural Language Processing (NLP), TF-IDF feature extraction, and a Linear Support Vector Machine (Linear SVM) classifier to identify potentially fraudulent job postings.

The project contains two separate workflows:

1. **Training workflow** – ingests and validates the dataset, preprocesses job-posting text, creates TF-IDF features, trains and evaluates a Linear SVM model, and saves the trained artifacts.
2. **Prediction workflow** – serves a web interface using **FastAPI**, accepts job-posting details, applies the saved preprocessing and model artifacts, and displays the classification result.

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-Web%20Framework-009688?logo=fastapi)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange?logo=scikitlearn)
![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-0194E2)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker)
![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-CI-2088FF?logo=githubactions)

## Application Preview

![Application Home Page](images/home_page.png)

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Features](#features)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [Repository Structure](#repository-structure)
- [Machine Learning Workflow](#machine-learning-workflow)
- [FastAPI Application](#fastapi-application)
- [Model Performance](#model-performance)
- [Installation and Local Setup](#installation-and-local-setup)
- [Run the Application](#run-the-application)
- [Train the Model](#train-the-model)
- [Run with Docker](#run-with-docker)
- [CI Workflow](#ci-workflow)
- [Experiment Tracking](#experiment-tracking)
- [Limitations and Future Improvements](#limitations-and-future-improvements)
- [Author](#author)

## Project Overview

Fraudulent job advertisements can mislead job seekers and may be used to collect money or personal information. Manually reviewing every job posting is difficult. This project applies machine learning to classify a job posting as **Genuine Job** or **Fraudulent Job** based on the textual information supplied by the user.

The implementation is organized as a modular machine learning project. Data ingestion, validation, transformation, model training, prediction, configuration management, and web request handling are separated into dedicated modules.

The web interface is implemented with **FastAPI**, **Jinja2 templates**, and **Bootstrap**. FastAPI receives the submitted form data, calls the prediction pipeline, and returns an HTML page containing the result.

> **Note:** The prediction is a model-generated classification, not a guarantee that a job advertisement is safe or fraudulent. Users should independently verify employers and job offers.

## Dataset

The project uses the Fake Job Posting Prediction dataset stored at `data/fake_job_postings.csv`.

| Property | Value |
|---|---:|
| Task | Binary classification |
| Total records | 17,880 |
| Genuine job postings | 17,014 |
| Fraudulent job postings | 866 |
| Target column | `fraudulent` |

The source dataset contains 18 columns. The model's text input is created from these five columns:

- `title`
- `company_profile`
- `description`
- `requirements`
- `benefits`

The target label is `fraudulent` (`0` for genuine and `1` for fraudulent).

## Features

- End-to-end machine learning workflow for job-posting classification.
- Modular data ingestion, validation, transformation, and training components.
- Text preprocessing using NLTK and BeautifulSoup.
- TF-IDF feature extraction using unigrams and bigrams.
- Linear SVM classifier with balanced class weights.
- Model evaluation using accuracy, precision, recall, F1-score, and ROC-AUC.
- MLflow experiment tracking for model parameters, metrics, and model logging.
- Serialized TF-IDF vectorizer and trained model for inference.
- FastAPI web application with an HTML form and Jinja2 rendering.
- Dockerfile for containerized execution.
- GitHub Actions workflow for continuous integration checks.

## System Architecture

The project has two related but separately executed workflows.

### 1. Training workflow

```text
                 data/fake_job_postings.csv
                            |
                            v
                     Data Ingestion
                            |
                            v
                    Data Validation
                            |
                            v
                  Data Transformation
                  - Combine text fields
                  - Clean and normalize text
                  - Train/test split
                  - Fit TF-IDF on training text
                            |
                            v
                      Model Trainer
                       Linear SVM
                            |
                 +----------+----------+
                 |                     |
                 v                     v
             MLflow               Saved artifacts
       Parameters / metrics       model.pkl
          / model log             preprocessor.pkl
```

### 2. Prediction workflow

```text
                 User's browser
                       |
                       | HTML form submission
                       v
                 FastAPI application
                      app.py
                       |
                       v
                Prediction Pipeline
                       |
                       v
                Prediction Component
                       |
              +--------+---------+
              |                  |
              v                  v
       TextPreprocessor     Saved TF-IDF vectorizer
              |                  |
              +--------+---------+
                       |
                       v
                 TF-IDF features
                       |
                       v
                 Linear SVM model
                       |
                       v
              Prediction classification
                       |
                       v
              Jinja2 HTML response
                       |
                       v
                  User's browser
```

The training workflow creates `preprocessor.pkl` and `model.pkl`. The prediction workflow loads and reuses these files; it does not train the model for each user request.

## Technology Stack

| Category | Technology | Purpose |
|---|---|---|
| Programming language | Python 3.12 | Main implementation language |
| Web framework | FastAPI | HTTP routes and form request handling |
| ASGI server | Uvicorn | Runs the FastAPI application |
| Frontend templates | Jinja2 | Renders dynamic HTML responses |
| UI styling | Bootstrap | Styles the web interface |
| Data processing | Pandas, NumPy | Dataset handling and numerical operations |
| NLP | NLTK, BeautifulSoup | Tokenization, stopword removal, lemmatization, and HTML cleanup |
| Machine learning | Scikit-learn | TF-IDF, data splitting, Linear SVM, and evaluation |
| Sparse matrices | SciPy | Stores transformed text features efficiently |
| Serialization | Joblib | Saves and loads the vectorizer and model |
| Experiment tracking | MLflow | Logs experiment parameters, metrics, and model information |
| Configuration | YAML, python-box | Stores and reads project settings |
| Containerization | Docker | Packages the application environment |
| Continuous integration | GitHub Actions | Runs automated installation and application checks |

## Repository Structure

```text
fake-job-posting-detection-sys-main/
│
├── .github/
│   └── workflows/
│       └── ci.yml                  # GitHub Actions CI workflow
│
├── artifacts/
│   ├── data_transformation/
│   │   └── preprocessor.pkl        # Fitted TF-IDF vectorizer
│   └── model_trainer/
│       └── model.pkl               # Trained Linear SVM model
│
├── configs/
│   ├── config.yaml                 # Artifact and data paths
│   ├── params.yaml                 # TF-IDF and model parameters
│   └── schema.yaml                 # Required dataset columns
│
├── data/
│   └── fake_job_postings.csv       # Original dataset
│
├── images/
│   └── home_page.png               # Application screenshot
│
├── notebooks/
│   ├── 01_eda.ipynb                # Exploratory data analysis
│   ├── 02_model_experiments.ipynb  # Algorithm experiments
│   └── 03_final_model_selection.ipynb # Final model selection
│
├── src/fake_job_detector/
│   ├── components/
│   │   ├── data_ingestion.py
│   │   ├── data_validation.py
│   │   ├── data_transformation.py
│   │   ├── model_trainer.py
│   │   └── prediction.py
│   ├── config/
│   │   └── configuration.py        # Configuration manager
│   ├── entity/
│   │   ├── config_entity.py        # Component configuration structures
│   │   └── artifact_entity.py      # Pipeline output structures
│   ├── pipeline/
│   │   ├── training_pipeline.py    # Training orchestration
│   │   └── prediction_pipeline.py  # Prediction orchestration
│   ├── utils/
│   │   ├── common.py               # Shared file/object utilities
│   │   └── text_preprocessor.py    # Reusable text preprocessing
│   ├── constants.py
│   ├── exception.py
│   ├── logger.py
│   └── mlflow_config.py
│
├── templates/
│   └── index.html                  # FastAPI/Jinja2 user interface
│
├── app.py                          # FastAPI application entry point
├── main.py                         # Model training entry point
├── setup.py                        # Python package setup
├── requirements.txt                # Runtime and project dependencies
├── requirements-local.txt          # Additional local/development dependencies
├── Dockerfile                      # Container build and startup instructions
├── .dockerignore
├── .gitignore
└── README.md
```

## Machine Learning Workflow

### 1. Data ingestion

`data_ingestion.py` copies the local source dataset from `data/fake_job_postings.csv` into the configured artifact location, `artifacts/data_ingestion/data.csv`.

### 2. Data validation

`data_validation.py` checks the dataset against the expected schema, including required columns, empty data, and duplicate column names. The validation status is written to the configured status file.

### 3. Data transformation

`data_transformation.py` performs the following operations:

1. Reads the ingested dataset.
2. Combines the five configured text columns into a single text field.
3. Cleans the text using the reusable `TextPreprocessor` in `utils/text_preprocessor.py`.
4. Splits the data into training and testing subsets using an 80:20 split and stratification.
5. Fits the TF-IDF vectorizer on training text and transforms the test text with that fitted vectorizer.
6. Saves the transformed sparse matrices and fitted vectorizer.

The configured TF-IDF parameters are:

| Parameter | Value |
|---|---:|
| `max_features` | 15,000 |
| `ngram_range` | `(1, 2)` |
| `min_df` | 2 |
| `max_df` | 0.95 |

The fitted vectorizer is saved as `artifacts/data_transformation/preprocessor.pkl`.

### 4. Model training and evaluation

`model_trainer.py` trains a Linear SVM classifier using the transformed training data. The configured model parameters include `C=1`, `class_weight="balanced"`, and `random_state=42`.

The model is evaluated on the held-out test data using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

The trained model is saved as `artifacts/model_trainer/model.pkl`. Experiment information is logged through MLflow.

### 5. Prediction

The prediction component loads the saved vectorizer and model when the prediction pipeline is initialized. For each submitted job posting, it:

1. Checks that the job title and description are provided.
2. Combines the supplied text fields.
3. Applies the same text-cleaning process used during training.
4. Checks that the cleaned text and resulting TF-IDF representation contain sufficient information.
5. Transforms the text using the saved TF-IDF vectorizer.
6. Predicts the class using the saved Linear SVM model.
7. Returns `Genuine Job`, `Fraudulent Job`, or an insufficient-information message.

## FastAPI Application

The web application is implemented in `app.py` using FastAPI. It uses `Jinja2Templates` to render `templates/index.html` and accepts form submissions using FastAPI's `Form` dependency.

### Available routes

| Method | Route | Purpose | Response |
|---|---|---|---|
| `GET` | `/` | Displays the job-posting form | HTML page |
| `POST` | `/` | Receives job details and runs the prediction pipeline | HTML page with prediction result |

The POST route accepts these form fields:

| Field | Description |
|---|---|
| `title` | Job title |
| `company_profile` | Company profile text |
| `description` | Job description |
| `requirements` | Job requirements |
| `benefits` | Job benefits |

FastAPI passes these values to `PredictionPipeline`. The returned prediction is included in the Jinja2 template context and displayed to the user.

The application also exposes FastAPI's automatically generated API documentation at `/docs` and `/redoc` when running locally. The implemented prediction interface is an HTML form; a separate JSON prediction endpoint is not currently implemented.

## Model Performance

The project README's reported evaluation results are shown below. These should be interpreted as the reported results for the selected model and evaluation run.

| Metric | Reported score |
|---|---:|
| Accuracy | 98.71% |
| Precision | 88.96% |
| Recall | 83.82% |
| F1-score | 86.31% |
| ROC-AUC | 98.23% |

**Selected model:** Linear SVM  
**Feature extraction:** TF-IDF Vectorizer

## Installation and Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/rushee-67/fake-job-posting-detection.git
cd fake-job-posting-detection
```

### 2. Create and activate a virtual environment

**Linux/macOS**

```bash
python3 -m venv myenv
source myenv/bin/activate
```

**Windows PowerShell**

```powershell
python -m venv myenv
.\myenv\Scripts\Activate.ps1
```

### 3. Install dependencies and the project package

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

### 4. Download the required NLTK resources

The text preprocessing implementation requires NLTK data resources. Download them with:

```bash
python -m nltk.downloader \
  stopwords \
  punkt \
  punkt_tab \
  averaged_perceptron_tagger \
  averaged_perceptron_tagger_eng \
  wordnet \
  omw-1.4
```

## Run the Application

The ZIP includes the trained model and fitted TF-IDF vectorizer under `artifacts/`. From the repository root, start the FastAPI application with Uvicorn:

```bash
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

Open the application in your browser:

```text
http://127.0.0.1:8000
```

FastAPI's generated documentation is available at:

```text
http://127.0.0.1:8000/docs
http://127.0.0.1:8000/redoc
```

> `app.py` defines the FastAPI application object named `app`; it does not start Uvicorn when executed directly with `python app.py`. Use the Uvicorn command above.

## Train the Model

To execute the training pipeline from the repository root:

```bash
python main.py
```

The training entry point runs the configured stages: data ingestion, data validation, data transformation, and model training. It creates or updates the generated artifacts under `artifacts/` and logs the experiment through MLflow.

After retraining, restart the web application so that its prediction component loads the updated model and vectorizer artifacts.

## Run with Docker

Build the image from the repository root:

```bash
docker build -t fake-job-posting-detection .
```

Run the container:

```bash
docker run --rm -p 10000:10000 fake-job-posting-detection
```

Open:

```text
http://localhost:10000
```

The Dockerfile starts Uvicorn on `0.0.0.0` and uses the `PORT` environment variable when provided, defaulting to port `10000`.

## CI Workflow

The GitHub Actions workflow is defined in `.github/workflows/ci.yml`. It runs on pushes to `main` and pull requests targeting `main`.

The workflow:

1. Checks out the repository.
2. Sets up Python 3.12.
3. Installs the dependencies.
4. Downloads the required NLTK resources.
5. Installs the project package in editable mode.
6. Verifies that the prediction pipeline can be imported.
7. Verifies that the FastAPI application can be imported.
8. Uses FastAPI's `TestClient` to check that `GET /` returns HTTP 200.

This workflow performs continuous integration checks. The supplied workflow does not include a Docker image push or an automated deployment step.

## Experiment Tracking

MLflow is configured in `src/fake_job_detector/mlflow_config.py` to use a local SQLite tracking backend:

```text
sqlite:///mlflow.db
```

The configured experiment name is `Fake Job Detection`. The model training component logs model parameters, evaluation metrics, and the trained model information.

The SQLite tracking store is for experiment tracking; the application does not use a conventional database to store user accounts, submitted job postings, or prediction history.

## Limitations and Future Improvements

The current implementation focuses on classifying submitted job-posting text. Potential future improvements include:

- Add a dedicated JSON REST endpoint for programmatic clients.
- Add automated tests for data validation, preprocessing, training, and prediction behavior.
- Make the training pipeline stop when data validation fails.
- Add model monitoring and a controlled model-retraining process.
- Introduce model versioning and a model registry workflow.
- Evaluate contextual text embeddings against the current TF-IDF representation.
- Add persistent storage if prediction history or user accounts become requirements.
- Add authentication and authorization if the application is exposed to users who need individual accounts.

## Author

**Rusheenddra Basani**

If you find this project useful, consider starring the repository.
