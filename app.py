from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from llm_assistant import answer_question
from model_utils import (
    BASE_DIR,
    DISCLAIMER,
    artifacts_exist,
    get_feature_defaults,
    get_feature_names,
    load_metadata,
    predict_dataframe,
    predict_single,
)


app = FastAPI(title="Breast Cancer AI Assistant")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
app.mount("/uploads", StaticFiles(directory=BASE_DIR / "uploads"), name="uploads")
templates = Jinja2Templates(directory=BASE_DIR / "templates")

UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)
LAST_CONTEXT: dict[str, Any] | None = None


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    metadata = load_metadata()
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "feature_names": get_feature_names(),
            "feature_defaults": get_feature_defaults(),
            "metadata": metadata,
            "model_ready": artifacts_exist(),
            "disclaimer": DISCLAIMER,
        },
    )


@app.get("/api/metadata")
async def metadata() -> dict[str, Any]:
    details = load_metadata()
    details["model_ready"] = artifacts_exist()
    details["disclaimer"] = DISCLAIMER
    return details


@app.post("/predict")
async def predict(payload: dict[str, Any]) -> JSONResponse:
    global LAST_CONTEXT
    try:
        result = predict_single(payload)
        LAST_CONTEXT = result
        return JSONResponse(result)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/upload")
async def upload_csv(file: UploadFile = File(...)) -> JSONResponse:
    global LAST_CONTEXT
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=422, detail="Please upload a CSV file.")

    upload_path = UPLOAD_DIR / Path(file.filename).name
    content = await file.read()
    upload_path.write_bytes(content)

    try:
        frame = pd.read_csv(upload_path)
        result = predict_dataframe(frame)
        result["filename"] = file.filename
        LAST_CONTEXT = result
        return JSONResponse(result)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/chat")
async def chat(question: str = Form(...)) -> dict[str, str]:
    if not question.strip():
        raise HTTPException(status_code=422, detail="Question cannot be empty.")
    response = await answer_question(question.strip(), LAST_CONTEXT, load_metadata())
    return {"answer": response}
