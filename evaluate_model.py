
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    roc_auc_score
)

from fake_job_detector.config.configuration import ConfigurationManager
from fake_job_detector.utils.text_preprocessor import TextPreprocessor


print("Loading dataset and configuration...", flush=True)

config = ConfigurationManager()

data_config = config.get_data_transformation_config()
prediction_config = config.get_prediction_pipeline_config()

df = pd.read_csv("data/fake_job_postings.csv")

# Combine original text columns
preprocessor = TextPreprocessor(data_config.text_columns)

df = preprocessor.create_text_feature(df)

X = df["text"]
y = df[data_config.target_column]

# Reproduce the original split BEFORE preprocessing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"Training records: {len(X_train)}", flush=True)
print(f"Testing records: {len(X_test)}", flush=True)

# Clean only test records
print("\nCleaning test records...", flush=True)

cleaned_test = []

for i, text in enumerate(X_test, start=1):
    cleaned_test.append(preprocessor.clean_text(text))

    if i % 250 == 0:
        print(f"Processed {i}/{len(X_test)}", flush=True)

X_test_cleaned = pd.Series(
    cleaned_test,
    index=X_test.index
)

# Load original trained artifacts
print("\nLoading saved model and vectorizer...", flush=True)

vectorizer = joblib.load(prediction_config.preprocessor_path)
model = joblib.load(prediction_config.model_path)

# Transform test data
X_test_tfidf = vectorizer.transform(X_test_cleaned)

print("Generating predictions...", flush=True)

y_pred = model.predict(X_test_tfidf)
decision_scores = model.decision_function(X_test_tfidf)

# Evaluation
print("\n========== MODEL EVALUATION ==========")

print("\nAccuracy:")
print(accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Genuine", "Fraudulent"],
    digits=4,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nROC-AUC:")
print(roc_auc_score(y_test, decision_scores))

fraud_detected = ((y_test == 1) & (y_pred == 1)).sum()
fraud_missed = ((y_test == 1) & (y_pred == 0)).sum()

print("\nFraudulent jobs in test set:", int(y_test.sum()))
print("Fraudulent jobs detected:", int(fraud_detected))
print("Fraudulent jobs missed:", int(fraud_missed))

print("\nEvaluation completed.")
