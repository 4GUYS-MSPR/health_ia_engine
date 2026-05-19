from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import re

app = FastAPI(
    title="HealthAI Coach - Engine",
    description="AI Microservice for sports/nutrition program classification",
    version="0.1.0",
)

# Load model and vectorizer on app startup
try:
    model = joblib.load("model/health_ai_model.pkl")
    vectorizer = joblib.load("model/tfidf_vectorizer.pkl")
except FileNotFoundError:
    raise RuntimeError("Error: Model files not found. Run train.py first.")


# Definition of the expected input schema from Django
class UserProfile(BaseModel):
    goal: str
    morphology: str
    pathology: str
    query: str


def clean_text(text: str) -> str:
    """Same cleaning algorithm as the training phase."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return text


@app.post("/recommend")
def recommend_program(profile: UserProfile):
    """
    Main Endpoint:
    Receives the profile, concatenates the information, vectorizes via TF-IDF,
    and uses the neural network (MLP) to predict the program.
    """
    try:
        # 1. Build the "Textual Feature" (Same strategy as training)
        combined_text = f"Goal: {profile.goal}. Morphology: {profile.morphology}. Pathology: {profile.pathology}. Query: {profile.query}"

        # 2. Cleaning
        cleaned = clean_text(combined_text)

        # 3. Vectorization (Transform text into numbers)
        x_input = vectorizer.transform([cleaned]).toarray()

        # 4. Prediction
        prediction = model.predict(x_input)

        # Extract probability / Confidence score (Optional but great for evaluations)
        probabilities = model.predict_proba(x_input)
        confidence = float(max(probabilities[0])) * 100

        return {
            "status": "success",
            "recommended_program_id": prediction[0],
            "confidence_score_percent": round(confidence, 2),
            "analyzed_text": cleaned,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
