from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from fastapi.staticfiles import StaticFiles
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from contextlib import asynccontextmanager
from pydantic import BaseModel, Field
from keras.models import load_model
import numpy as np
import pickle
import re


# Model Path (BIGRU)
model_path = "Artifacts/BIGRU_Model.keras"

# Tokenizer Path
tokenizer_path = "Artifacts/tokenizer.pkl"

#C. Max Sequence Length
max_sequence_length = 50

# Emotion Labels
emotion_labels = ["sadness", "joy", "love", "anger", "fear", "surprise"]

# Emotion Emojis
EMOTION_EMOJIS = {
    "sadness": "😢",
    "joy": "😄",
    "love": "❤️",
    "anger": "😠",
    "fear": "😨",
    "surprise": "😲",
}

#Preprocess the upcoming text

def preprocess_text(text : str)->str:
    text = text.lower()
    text = re.sub(r"'","",text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

#=======================================================================
# Request & Response Schemas
# Input Schema
class TextInput(BaseModel):
    text : str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description='Sentence to analyze',
        json_schema_extra={'example' : 'I feel so happy and excited'}
    )


# Predicted Output Schema
class PredictionResponse(BaseModel):
    text : str
    predicted_emotion : str 
    confidence : float
    all_probabilities : dict[str, float]

# Health Response Schema
class HealthResponse(BaseModel):
    status : str 
    model_loaded : bool

#=======================================================================

# Model Loading & Lifespan Management

#Load the model & tokenizer once the server starts
dl_model = {}

@asynccontextmanager
async def lifespan(app : FastAPI):
    print('Loading the model & tokenizer...')
    dl_model['BIGRU'] = load_model(model_path) #BIGRU Model
    
    with open(tokenizer_path, 'rb') as file:
        dl_model['Tokenizer'] = pickle.load(file)
        
    print('Models are loaded successfully...')
    
    yield # Model is waiting for request.
    
    dl_model.clear() #After server closed model will be remove from memory
    
    
#=======================================================================

# Mount the static files to the FastAPI app

app = FastAPI(
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_headers=["*"],
    allow_methods=["*"]
)

app.mount('/static', StaticFiles(directory='static'), name='static')


#=======================================================================

# API Endpoints

# 1. Serve UI at homepage ('/')
@app.get('/', include_in_schema=False)
def serve_ui():
    return FileResponse('static/index.html')



# 2. Health Check Endpoint ('/health')
@app.get('/health', response_model=HealthResponse)
def health_check():
    return HealthResponse(status='Server is running...',model_loaded=bool(dl_model))



# 3. Predict Emotion Endpoint ('/predict')
@app.post('/predict', response_model=PredictionResponse)
def prediction_emotion(text_input: TextInput):
    
    BIGRU_model = dl_model.get("BIGRU")
    tokenizer_model = dl_model.get("Tokenizer")
    
    if BIGRU_model is None or tokenizer_model is None:
        raise HTTPException(status_code=503,detail='Model is not loaded yet. Please try again!')
    
    # 1. cleans the input sentences
    cleaned_text = preprocess_text(text_input.text)
    
    #2. convert the words into numeric using tokenizer
    tokenized_text = tokenizer_model.texts_to_sequences([cleaned_text])
    
    
    #3. pad the sequences to ensure uniform length
    padded_sequence = pad_sequences(
        tokenized_text,
        maxlen = max_sequence_length,
        padding = 'post',
        truncating = 'post'
    )
    
    probabilities = BIGRU_model.predict(padded_sequence)[0]

    #4. Run prediction using BIGRU model
    top_emotion_index = int(np.argmax(probabilities))
    all_probabilities = {
        label : float(prob) for prob, label in zip(probabilities, emotion_labels)
    }
    
    
    #5. Return prediction response
    return PredictionResponse(
        text = text_input.text,
        predicted_emotion=emotion_labels[top_emotion_index],
        confidence=float(probabilities[top_emotion_index]),
        all_probabilities=all_probabilities
    )
    
    
