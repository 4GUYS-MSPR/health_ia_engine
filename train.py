import os
import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report
import joblib

# Create model directory if it doesn't exist
os.makedirs("model", exist_ok=True)

# ---------------------------------------------------------
# STEP 2: Data Generation and Preparation
# ---------------------------------------------------------
def generate_synthetic_data(n_samples=500):
    """
    Generates a synthetic dataset simulating Django backend requests.
    Mixes Goal, Morphology, Pathology and a free text query to predict a program category.
    """
    np.random.seed(42)
    
    goals = ["Weight loss", "Muscle gain", "Fitness", "Cardio"]
    morphologies = ["Ectomorph", "Mesomorph", "Endomorph"]
    pathologies = ["None", "Fragile knee", "Asthma", "Type 2 Diabetes", "Back pain"]
    queries = [
        "I am looking for a gentle sport without impact",
        "I want to lift heavy and build muscle",
        "I want to slim down before summer",
        "I need to regain my breath",
        "Adapted exercises so I don't hurt my back"
    ]
    
    # Target programs (Labels)
    programs = ["PROGRAM_GENTLE_YOGA", "PROGRAM_HYPERTROPHY", "PROGRAM_CARDIO_HIIT", "PROGRAM_REHABILITATION"]

    data = []
    for _ in range(n_samples):
        g = np.random.choice(goals)
        m = np.random.choice(morphologies)
        p = np.random.choice(pathologies)
        q = np.random.choice(queries)
        
        # Basic rule to assign synthetic labels
        if "back" in p.lower() or "knee" in p.lower() or "gentle" in q.lower():
            label = "PROGRAM_GENTLE_YOGA"
        elif "muscle" in g.lower() or "heavy" in q.lower():
            label = "PROGRAM_HYPERTROPHY"
        elif "weight" in g.lower() or "breath" in q.lower() or "Cardio" in g:
            label = "PROGRAM_CARDIO_HIIT"
        else:
            label = "PROGRAM_REHABILITATION"

        # Concatenate features into a single rich text
        combined_text = f"Goal: {g}. Morphology: {m}. Pathology: {p}. Query: {q}"
        data.append({"text_feature": combined_text, "program_id": label})
        
    return pd.DataFrame(data)

def clean_text(text):
    """
    NLP cleaning: lowercase, remove special characters.
    Justification (Defense): Homogenizes data, reduces dimensionality (noise)
    to facilitate keyword extraction during vectorization.
    """
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    return text

print("Generating and preparing data...")
df = generate_synthetic_data(800)
df["cleaned_text"] = df["text_feature"].apply(clean_text)

# ---------------------------------------------------------
# NLP Vectorization (TF-IDF Method)
# ---------------------------------------------------------
# Justification (Defense): TF-IDF (Term Frequency-Inverse Document Frequency)
# assigns more weight to rare/specific words and less to common words.
vectorizer = TfidfVectorizer(max_features=500)
X = vectorizer.fit_transform(df["cleaned_text"]).toarray()
y = df["program_id"]

# Train / Test Split (80% / 20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---------------------------------------------------------
# STEP 3 & 4: Model, GridSearchCV and Evaluation
# ---------------------------------------------------------
print("Configuring GridSearch for the model...")

# Model Justification (Defense): The MLP (Multi-Layer Perceptron) architecture
# is a fundamental neural network highly effective at capturing non-linear
# relationships in TF-IDF vectorized text data.
mlp = MLPClassifier(max_iter=500, random_state=42)

# Hyperparameter Grid (Justification: Prevent overfitting and optimize topology)
param_grid = {
    'hidden_layer_sizes': [(50,), (50, 10)], # Test different hidden layer architectures
    'activation': ['relu', 'tanh'],          # Test different activation functions
    'alpha': [0.0001, 0.001]                 # Regularization term (L2 penalty)
}

# GridSearchCV: Cross-validation with 3 folds (cv=3)
grid_search = GridSearchCV(mlp, param_grid, cv=3, n_jobs=-1, verbose=1)

print("Starting training (Hyperparameter Tuning)...")
grid_search.fit(X_train, y_train)

# Best model found
best_model = grid_search.best_estimator_
print(f"Best hyperparameters found: {grid_search.best_params_}")

# Evaluation on the test set
print("\nEvaluating the best model on the test set:")
y_pred = best_model.predict(X_test)

# Metrics Justification (Defense):
# - Precision: How many of the predicted "Yoga" programs are ACTUALLY "Yoga".
# - Recall: Did we successfully identify ALL the cases requiring "Yoga".
# - F1-Score: The harmonic mean of both, the ideal metric for imbalanced classes.
print(classification_report(y_test, y_pred))

# Save artifacts (For the microservice)
joblib.dump(best_model, "model/health_ai_model.pkl")
joblib.dump(vectorizer, "model/tfidf_vectorizer.pkl")
print("Model and vectorizer successfully saved in the 'model/' directory!")