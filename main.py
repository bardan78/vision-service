import base64
import io
import uuid
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field
from fast_plate_ocr import LicensePlateRecognizer

MODEL_NAME = "cct-xs-v1-global-model"

# --- Definicje modeli danych (zgodne z API OpenAI) ---
class ImageUrl(BaseModel):
    url: str

class ContentItem(BaseModel):
    type: str
    image_url: ImageUrl

class Message(BaseModel):
    role: str
    content: list[ContentItem]

class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[Message]

class ResponseMessage(BaseModel):
    role: str = "assistant"
    content: str

class Choice(BaseModel):
    index: int = 0
    message: ResponseMessage

class ChatCompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4()}")
    object: str = "chat.completion"
    model: str
    choices: list[Choice]

# --- Zarządzanie cyklem życia aplikacji i modelem ---

ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Ładowanie modelu przy starcie aplikacji
    print("Ładowanie modelu FastPlateOCR...")
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    ml_models["plate_recognizer"] = LicensePlateRecognizer(MODEL_NAME, providers=providers)
    print("✅ Model załadowany i gotowy do pracy na GPU!")
    yield
    # Czyszczenie przy zamykaniu aplikacji
    ml_models.clear()

app = FastAPI(lifespan=lifespan)

# --- Endpoint API ---

@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(request: ChatCompletionRequest):
    # Wyciąganie danych obrazu z zapytania
    base64_data = request.messages[0].content[0].image_url.url.split(",")[1]
    image_bytes = base64.b64decode(base64_data)
    image_np = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(image_np, cv2.IMREAD_COLOR)

    # Uruchomienie rozpoznawania
    recognizer = ml_models["plate_recognizer"]
    results = recognizer.run(image)

    # Formatowanie odpowiedzi
    recognized_text = ", ".join(results) if results else "Nie rozpoznano tablicy."

    response_message = ResponseMessage(content=recognized_text)
    choice = Choice(message=response_message)
    return ChatCompletionResponse(model=request.model, choices=[choice])
