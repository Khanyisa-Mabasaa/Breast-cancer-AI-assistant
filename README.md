# Breast Cancer AI Assistant

A FastAPI web application converted from the original Google Colab breast cancer notebook. It trains a TensorFlow/Keras 1D CNN on `sklearn.datasets.load_breast_cancer`, saves the model, serves manual and CSV predictions, displays model charts, and provides safe LLM-powered explanations.

## Safety Notice

This tool is for educational purposes only and does not replace professional medical advice. It explains a machine-learning model output and must not be used as a medical diagnosis.

## Setup

```bash
pip install -r requirements.txt
copy .env.example .env
```

Add your OpenAI API key to `.env`:

```text
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o-mini
```

The app still runs without an API key, but the chat panel uses a built-in safe fallback explanation.

## Train the Model

```bash
python train_model.py
```

The training script uses the notebook's TensorFlow/Keras 1D CNN when TensorFlow is installed. If TensorFlow is not available on the machine, it trains a scikit-learn neural-network fallback so the dashboard can still run and demonstrate the full workflow.

This creates:

- `models/breast_cancer_cnn.keras`
- `models/breast_cancer_mlp.joblib` when the fallback is used
- `models/scaler.joblib`
- `models/metadata.json`
- `static/confusion_matrix.png`
- `static/learning_curve_accuracy.png`
- `static/learning_curve_loss.png`
- `uploads/sample_breast_cancer_features.csv`

## Run the Web App

```bash
uvicorn app:app --reload
```

Open:

```text
http://127.0.0.1:8000
```

## Features

- Manual entry for all 30 diagnosis features
- CSV upload prediction
- Benign/malignant result with confidence score
- Saved model accuracy and confusion matrix
- Training and validation learning curves
- LLM explanation chat for predictions, metrics, limitations, and next steps
- Medical safety disclaimer and non-diagnostic wording

## CSV Format

The CSV must include the 30 breast cancer feature columns from the sklearn dataset, for example:

- `mean radius`
- `mean texture`
- `mean perimeter`
- `mean area`
- `mean smoothness`

After training, use `uploads/sample_breast_cancer_features.csv` as a template.

## Project Structure

```text
app.py
train_model.py
model_utils.py
llm_assistant.py
requirements.txt
.env.example
README.md
models/
static/style.css
static/script.js
templates/index.html
uploads/
```
