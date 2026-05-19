# HealthAI Coach - NLP Recommendation Microservice

## Overview

This repository contains the Machine Learning microservice for the **HealthAI Coach** application. Built with **FastAPI** and **Scikit-learn**, this service acts as an intelligent recommendation engine. It processes user context (fitness goals, morphology, pathologies, and free-text queries) sent by the main Django backend and predicts the most suitable training or nutritional program using a supervised Natural Language Processing (NLP) classification model.

This service is designed to be fully autonomous, handling its own data vectorization, model training, hyperparameter tuning, and API serving.

## Architecture

* **API Framework:** FastAPI (chosen for high performance, asynchronous support, and automatic OpenAPI documentation).
* **Machine Learning Engine:** Scikit-learn (utilizing robust algorithms like Random Forest / MLP).
* **Data Processing:** Pandas, NumPy, and TF-IDF Vectorization.
* **Integration:** Exposes a RESTful JSON endpoint, keeping the AI logic strictly decoupled from the main Django application and its PostgreSQL database.

## Key Features

* **End-to-End ML Pipeline:** Contains dedicated scripts to generate synthetic data, clean text inputs, and train the model.
* **Automated Hyperparameter Tuning:** Integrates `GridSearchCV` to systematically find the optimal model parameters, maximizing Accuracy, Precision, Recall, and F1-Scores.
* **Stateless Predictions:** The API loads the pre-trained model (`.pkl`) into memory and delivers millisecond-response predictions without requiring database queries.

## Quick Start

### 1. Setup the Environment

Create a virtual environment and install the required dependencies.

```bash
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
pip install -r requirements.txt

```

### 2. Train and Adjust the Model

Before starting the API, you must run the training pipeline. This script will evaluate the model, print the classification metrics to the console, and save the finalized model and vectorizer as `.pkl` files.

```bash
python train.py

```

### 3. Run the Microservice

Start the FastAPI server using Uvicorn.

```bash
uvicorn main:app --reload

```

The API will be accessible at `http://127.0.0.1:8000`. You can test the endpoints via the interactive Swagger UI at `http://127.0.0.1:8000/docs`.

## API Reference

### `POST /recommend`

Analyzes user inputs and returns the optimal program recommendation.

**Sample Request Body:**

```json
{
  "goal": "Weight loss",
  "morphology": "Endomorph",
  "pathology": "Knee pain",
  "user_text": "I am looking for a gentle routine to lose weight without putting stress on my joints."
}

```

**Sample Response:**

```json
{
  "recommended_program": "Program_Low_Impact_Cardio",
  "status": "success"
}

```