
from fake_job_detector.entity.config_entity import (
    PredictionPipelineConfig
)

from fake_job_detector.utils.common import load_object
from fake_job_detector.utils.text_preprocessor import TextPreprocessor


class Prediction:

    def __init__(
        self,
        config: PredictionPipelineConfig
    ):

        self.config = config

        self.preprocessor = TextPreprocessor(
            text_columns=[]
        )

    def load_artifacts(self):

        vectorizer = load_object(
            self.config.preprocessor_path
        )

        model = load_object(
            self.config.model_path
        )

        return vectorizer, model

    def predict(
        self,
        title,
        company_profile,
        description,
        requirements,
        benefits
    ):

        print("1. Validating input...")

        # Required field validation
        if not title or not title.strip():
            return "Insufficient Information: Job title is required."

        if not description or not description.strip():
            return "Insufficient Information: Job description is required."

        print("2. Loading artifacts...")
        vectorizer, model = self.load_artifacts()

        print("3. Creating text...")

        text = self.preprocessor.create_text(
            title,
            company_profile,
            description,
            requirements,
            benefits
        )

        print("4. Cleaning text...")

        text = self.preprocessor.clean_text(text)

        # Check whether meaningful vocabulary remains
        cleaned_words = text.split()

        if len(cleaned_words) < 3:
            return (
                "Insufficient Information: "
                "Please provide a meaningful job description."
            )

        print("5. Vectorizing...")

        text_vector = vectorizer.transform([text])

        # Check vocabulary coverage
        recognized_features = text_vector.nnz

        print("Recognized TF-IDF features:", recognized_features)

        if recognized_features < 3:
            return (
                "Insufficient Information: "
                "The provided text contains too little "
                "recognizable job-related information."
            )

        print("6. Predicting...")

        prediction = model.predict(text_vector)

        print("7. Done")

        return (
            "Fraudulent Job"
            if prediction[0] == 1
            else "Genuine Job"
        )
