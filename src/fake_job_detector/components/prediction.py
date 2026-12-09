
import re

from wordfreq import zipf_frequency

from fake_job_detector.entity.config_entity import (
    PredictionPipelineConfig
)

from fake_job_detector.utils.common import load_object
from fake_job_detector.utils.text_preprocessor import TextPreprocessor


class Prediction:

    def __init__(self, config: PredictionPipelineConfig):

        self.config = config

        print("Initializing prediction component...")

        self.preprocessor = TextPreprocessor(
            text_columns=[]
        )

        # Load model artifacts only once
        print("Loading model artifacts...")

        self.vectorizer = load_object(
            self.config.preprocessor_path
        )

        self.model = load_object(
            self.config.model_path
        )

        print("Prediction component initialized successfully.")

    def is_meaningful_text(self, text, min_words=3):

        """
        Validate whether text contains recognizable English words.
        """

        words = re.findall(r"[a-zA-Z]+", text.lower())

        if len(words) < min_words:
            return False

        recognized_words = [
            word for word in words
            if zipf_frequency(word, "en") >= 2.0
        ]

        recognized_ratio = (
            len(recognized_words) / len(words)
        )

        return (
            len(recognized_words) >= min_words
            and recognized_ratio >= 0.5
        )

    def predict(
        self,
        title,
        company_profile,
        description,
        requirements,
        benefits
    ):

        # Step 1: Required field validation
        if not title or not title.strip():
            return "Insufficient Information: Job title is required."

        if not description or not description.strip():
            return "Insufficient Information: Job description is required."

        # Step 2: Validate every provided field
        fields = {
            "Job Title": (title, 2),
            "Company Profile": (company_profile, 3),
            "Job Description": (description, 3),
            "Requirements": (requirements, 3),
            "Benefits": (benefits, 3)
        }

        for field_name, (field_value, min_words) in fields.items():

            # Optional fields may remain empty
            if not field_value or not field_value.strip():
                continue

            if not self.is_meaningful_text(
                field_value,
                min_words=min_words
            ):

                return (
                    f"Insufficient Information: "
                    f"Please provide meaningful text in {field_name}."
                )

        # Step 3: Combine validated fields
        text = self.preprocessor.create_text(
            title,
            company_profile,
            description,
            requirements,
            benefits
        )

        # Step 4: Clean text
        text = self.preprocessor.clean_text(text)

        if len(text.split()) < 3:
            return (
                "Insufficient Information: "
                "Please provide meaningful job details."
            )

        # Step 5: TF-IDF vectorization
        text_vector = self.vectorizer.transform([text])

        if text_vector.nnz < 3:
            return (
                "Insufficient Information: "
                "The provided text contains too little "
                "recognizable job-related information."
            )

        # Step 6: Model prediction
        prediction = self.model.predict(text_vector)

        return (
            "Fraudulent Job"
            if prediction[0] == 1
            else "Genuine Job"
        )
