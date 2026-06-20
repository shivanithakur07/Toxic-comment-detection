from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from detector import ToxicityDetector
from fastapi.middleware.cors import CORSMiddleware
import os
import pandas as pd

app = FastAPI(title="Toxicity Detection API")

# Enable CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

detector = ToxicityDetector()

class TextInput(BaseModel):
    text: str

class FeedbackInput(BaseModel):
    text: str
    is_toxic: bool

class WordInput(BaseModel):
    word: str

@app.post("/predict")
async def predict(input: TextInput):
    if not input.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    return detector.predict(input.text)

@app.post("/feedback")
async def feedback(input: FeedbackInput):
    detector.add_training_example(input.text, input.is_toxic)
    return {"status": "success", "message": "Feedback recorded"}

@app.post("/add-word")
async def add_word(input: WordInput):
    if detector.add_toxic_word(input.word):
        return {"status": "success", "message": f"Added: {input.word}"}
    return {"status": "error", "message": "Word already exists or invalid"}

@app.post("/train")
async def train():
    result = detector.train()
    if result:
        accuracy, samples = result
        return {"status": "success", "accuracy": accuracy, "samples": samples}
    return {"status": "error", "message": "Training failed"}

@app.get("/stats")
async def stats():
    toxic_terms_count = len(detector.toxic_words)
    
    user_examples = 0
    toxic_examples = 0
    if os.path.exists("data/user_feedback.csv"):
        df = pd.read_csv("data/user_feedback.csv")
        user_examples = len(df)
        toxic_examples = int(df['hate_label'].sum())
    
    return {
        "toxic_terms_count": toxic_terms_count,
        "user_examples_count": user_examples,
        "toxic_examples_count": toxic_examples,
        "safe_examples_count": user_examples - toxic_examples
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
