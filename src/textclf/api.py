import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

from .config import ARTIFACTS_DIR

app = FastAPI(title="Chinese Text Classification API")

model = joblib.load(ARTIFACTS_DIR / "sklearn_pipeline.joblib")


class PredictRequest(BaseModel):
    text: str = Field(..., description="待分类的中文文本", examples=["这家餐厅味道很好，下次还会再来。"])


class PredictResponse(BaseModel):
    label: str
    probabilities: dict[str, float]


@app.get("/")
def root():
    return {"message": "Text classification service is running."}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    pred = model.predict([req.text])[0]
    proba = model.predict_proba([req.text])[0]

    label_list = list(model.classes_)
    prob_map = {label: float(p) for label, p in zip(label_list, proba)}

    return {
        "label": pred,
        "probabilities": prob_map,
    }
