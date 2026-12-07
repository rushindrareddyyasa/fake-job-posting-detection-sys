
from fake_job_detector.entity.config_entity import (
    PredictionPipelineConfig
)

from fake_job_detector.utils.common import load_object
from fake_job_detector.utils.text_preprocessor import TextPreprocessor


class Prediction:

    def __init__(self, config: PredictionPipelineConfig):

        self.config = config

        print("Initializing prediction component...")

        # Initialize text preprocessing once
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

    def predict(
        self,
        title,
        company_profile,
        description,
        requirements,
        benefits
    ):

        if not title or not title.strip():
            return "Insufficient Information: Job title is required."

        if not description or not description.strip():
            return "Insufficient Information: Job description is required."

        text = self.preprocessor.create_text(
            title,
            company_profile,
            description,
            requirements,
            benefits
        )

        text = self.preprocessor.clean_text(text)

        if len(text.split()) < 3:
            return "Insufficient Information: Please provide a meaningful job description."

        text_vector = self.vectorizer.transform([text])

        if text_vector.nnz < 3:
            return "Insufficient Information: The provided text contains too little recognizable job-related information."

        prediction = self.model.predict(text_vector)

        return (
            "Fraudulent Job"
            if prediction[0] == 1
            else "Genuine Job"
        )
