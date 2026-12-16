# Undertone: Emotion Analysis

A web app that detects the emotion in an English sentence using a BiGRU model, served with FastAPI.

## Live demo

🚀 **[Try Emotion Prediction](https://emotion-prediction-32cd.onrender.com)**

> If the app has been idle, the first load may take a minute while the server wakes up.

## Features

- Detects six emotions: sadness, joy, love, anger, fear and surprise
- Shows the confidence score for every emotion
- Responsive interface with light and dark themes
- Recent history saved in your browser

## Tech stack

- **Model:** BiGRU (TensorFlow / Keras)
- **Backend:** FastAPI, Uvicorn
- **Frontend:** HTML, CSS, JavaScript

## Project structure

```
├── main.py
├── requirements.txt
├── .python-version
├── Artifacts/
│   ├── BIGRU_Model.keras
│   └── tokenizer.pkl
└── static/
    ├── index.html
    ├── style.css
    └── script.js
```

## Run locally

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Open http://127.0.0.1:8000. API docs are at http://127.0.0.1:8000/docs.

## API

| Method | Endpoint   | Description                  |
| ------ | ---------- | ---------------------------- |
| GET    | `/`        | Web interface                |
| GET    | `/health`  | Server and model status      |
| POST   | `/predict` | Predict a sentence's emotion |

Request body for `/predict`:

```json
{ "text": "I feel so happy and excited" }
```

The response contains `text`, `predicted_emotion`, `confidence` and `all_probabilities`.

## Deploy on Render

- **Build command:** `pip install -r requirements.txt`
- **Start command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`

## Limitations

The model expects English text, and only the first 50 words of a sentence are used.
