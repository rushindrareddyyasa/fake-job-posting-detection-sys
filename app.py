
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from fake_job_detector.pipeline.prediction_pipeline import PredictionPipeline


# Initialize FastAPI
app = FastAPI(
    title="Fake Job Posting Detection System",
    description="ML-powered fraudulent job posting detection API",
    version="1.0.0"
)

# Initialize templates
templates = Jinja2Templates(directory="templates")

# Initialize prediction pipeline
pipeline = PredictionPipeline()


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "prediction": None,
            "confidence": None
        }
    )


@app.post("/", response_class=HTMLResponse)
async def predict_job(
    request: Request,
    title: str = Form(""),
    company_profile: str = Form(""),
    description: str = Form(""),
    requirements: str = Form(""),
    benefits: str = Form("")
):

    prediction = pipeline.predict(
        title,
        company_profile,
        description,
        requirements,
        benefits
    )

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "prediction": prediction,
            "confidence": None
        }
    )
