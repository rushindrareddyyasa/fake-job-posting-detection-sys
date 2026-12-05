
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from fake_job_detector.config.configuration import ConfigurationManager
from fake_job_detector.utils.text_preprocessor import TextPreprocessor


print("Loading dataset...", flush=True)

config = ConfigurationManager()
data_config = config.get_data_transformation_config()
prediction_config = config.get_prediction_pipeline_config()

df = pd.read_csv("data/fake_job_postings.csv")

preprocessor = TextPreprocessor(data_config.text_columns)

df = preprocessor.create_text_feature(df)

# Reproduce the original stratified split
train_idx, test_idx = train_test_split(
    df.index,
    test_size=0.2,
    random_state=42,
    stratify=df[data_config.target_column]
)

test_df = df.loc[test_idx].copy()
y_test = test_df[data_config.target_column]

model = joblib.load(prediction_config.model_path)
vectorizer = joblib.load(prediction_config.preprocessor_path)


def evaluate_variant(name, remove_company=False):

    cleaned_texts = []

    print(f"\nProcessing: {name}", flush=True)

    for i, (_, row) in enumerate(test_df.iterrows(), start=1):

        company = "" if remove_company else row["company_profile"]

        text = preprocessor.create_text(
            row["title"],
            company,
            row["description"],
            row["requirements"],
            row["benefits"]
        )

        cleaned_texts.append(preprocessor.clean_text(text))

        if i % 250 == 0:
            print(f"Processed {i}/{len(test_df)}", flush=True)

    X = vectorizer.transform(cleaned_texts)

    predictions = model.predict(X)
    scores = model.decision_function(X)

    print(f"\n========== {name} ==========")

    print("Accuracy:", round(accuracy_score(y_test, predictions), 4))

    print(
        "Fraud Precision:",
        round(precision_score(y_test, predictions, zero_division=0), 4)
    )

    print(
        "Fraud Recall:",
        round(recall_score(y_test, predictions, zero_division=0), 4)
    )

    print(
        "Fraud F1:",
        round(f1_score(y_test, predictions, zero_division=0), 4)
    )

    print("ROC-AUC:", round(roc_auc_score(y_test, scores), 4))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))


evaluate_variant("A - All five fields", remove_company=False)

evaluate_variant("B - Without company profile", remove_company=True)

print("\nField ablation experiment completed.")
