
from fake_job_detector.pipeline.prediction_pipeline import PredictionPipeline
from fake_job_detector.utils.common import load_object
from fake_job_detector.config.configuration import ConfigurationManager

# Load model and vectorizer
config = ConfigurationManager().get_prediction_pipeline_config()

vectorizer = load_object(config.preprocessor_path)
model = load_object(config.model_path)

pipeline = PredictionPipeline()

# Test cases
test_cases = [
    {
        "title": "Software Engineer",
        "company": "ABC Technologies",
        "description": """
        We are looking for a software engineer
        with Python and Django experience.
        The candidate will develop applications,
        work with our engineering team and
        participate in code reviews.
        """,
        "requirements": "BTech in Computer Science, Python, SQL, Django.",
        "benefits": "Health insurance, paid leave, competitive salary."
    },
    
    {
        "title": "Work From Home Data Entry Executive",
        "company": """
        Global Career Solutions Inc. is a leading
        multinational recruitment company providing
        employment opportunities worldwide.
        We are expanding our operations and hiring
        candidates for remote positions.
        """,
        "description": """
        We are urgently hiring work-from-home data
        entry executives. No experience or technical
        skills required. Earn 50000 to 80000 per month
        by working just 2 hours daily. Immediate joining
        available. No interview required. Selected
        candidates must pay a refundable registration
        fee of 2500 to receive their laptop and
        onboarding kit. Guaranteed job placement with
        100 percent salary growth.
        """,
        "requirements": """
        No educational qualification required.
        No previous experience needed.
        Basic typing skills.
        Must have a personal bank account.
        Immediate availability.
        """,
        "benefits": """
        Work from home. Salary up to 80000 per month.
        No interview process. Guaranteed employment.
        Flexible working hours.
        Free international job opportunities after
        registration.
        """
    },

    {
        "title": "Random gibberish",
        "company": "asdfghjkl",
        "description": "qwertyuiop zxcvbnm",
        "requirements": "lkjhgfdsa",
        "benefits": "poiuytrewq"
    }
]

for i, item in enumerate(test_cases, 1):

    text = pipeline.prediction.preprocessor.create_text(
        item["title"],
        item["company"],
        item["description"],
        item["requirements"],
        item["benefits"]
    )

    cleaned = pipeline.prediction.preprocessor.clean_text(text)

    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)[0]
    score = model.decision_function(vector)[0]

    print(f"\nTEST CASE {i}")
    print("Cleaned text:", cleaned[:300])
    print("Non-zero TF-IDF features:", vector.nnz)
    print("Prediction:", prediction)
    print("Decision score:", score)
    print("Classes:", model.classes_)


print("\n========== FIELD IMPACT TEST ==========")

fake_job = {
    "title": "Work From Home Data Entry Executive",
    "company": """
    Global Career Solutions Inc. is a leading
    multinational recruitment company providing
    employment opportunities worldwide.
    We are expanding our operations and hiring
    candidates for remote positions.
    """,
    "description": """
    We are urgently hiring work-from-home data
    entry executives. No experience or technical
    skills required. Earn 50000 to 80000 per month
    by working just 2 hours daily. Immediate joining
    available. No interview required. Selected
    candidates must pay a refundable registration
    fee of 2500 to receive their laptop and
    onboarding kit. Guaranteed job placement with
    100 percent salary growth.
    """,
    "requirements": """
    No educational qualification required.
    No previous experience needed.
    Basic typing skills.
    Must have a personal bank account.
    Immediate availability.
    """,
    "benefits": """
    Work from home. Salary up to 80000 per month.
    No interview process. Guaranteed employment.
    Flexible working hours.
    Free international job opportunities after
    registration.
    """
}

vectorizer = load_object(config.preprocessor_path)
model = load_object(config.model_path)

cases = [
    ("All fields", fake_job),
    ("Without company profile", {**fake_job, "company": ""}),
    ("Description only", {
        **fake_job,
        "company": "",
        "requirements": "",
        "benefits": ""
    }),
    ("Title and description", {
        **fake_job,
        "company": "",
        "requirements": "",
        "benefits": ""
    })
]

for name, item in cases:
    text = pipeline.prediction.preprocessor.create_text(
        item["title"],
        item["company"],
        item["description"],
        item["requirements"],
        item["benefits"]
    )

    cleaned = pipeline.prediction.preprocessor.clean_text(text)
    vector = vectorizer.transform([cleaned])

    print(
        f"{name}: "
        f"Prediction={model.predict(vector)[0]}, "
        f"Score={model.decision_function(vector)[0]:.6f}"
    )

