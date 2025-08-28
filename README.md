# Prompt Optimizer with Reinforcement Learning

This project implements a sophisticated, production-grade meta-model that automatically rewrites and optimizes user prompts to maximize downstream AI model performance. It is built using a microservices architecture and features custom-trained machine learning models for Natural Language Understanding (NLU) and prompt generation.

## Project Overview

The system is designed as a "Prompt Optimizer" that sits between a user and a large language model (LLM). It takes a user's initial, often simple prompt, and rewrites it into a more detailed and effective one. This process is driven by two core intelligent services:

1.  **NLU Service:** Analyzes the user's prompt to determine its `task_type` (e.g., coding, creative writing) and `quality_score`.
2.  **Optimization Service:** Uses a fine-tuned sequence-to-sequence (T5) model to generate a new, improved prompt based on the original text and NLU analysis.

The entire system is orchestrated by an API Gateway which also logs every transaction to a local SQLite database.

## Features

- **Microservices Architecture:** A scalable design with three independent services: API Gateway, NLU Service, and Optimization Service.
- **Intelligent NLU:** Utilizes a custom-trained DistilBERT model to classify prompt intent and assess quality.
- **Generative Prompt Optimization:** Employs a fine-tuned T5-small model to intelligently rewrite and enhance user prompts.
- **RESTful API:** A clean, documented API built with FastAPI, featuring an interactive Swagger UI for easy testing.
- **Persistent Logging:** All optimization requests and responses are logged to a SQLite database for tracking and future analysis.

## Technology Stack

- **Backend:** Python 3.10+
- **API Framework:** FastAPI
- **ML/AI Frameworks:** PyTorch, Hugging Face Transformers
- **Database:** SQLite
- **Environment:** Python Virtual Environment (`venv`)

## Setup and Installation

1.  **Clone the repository:**
    ```bash
    git clone <your-repo-url>
    cd prompt-optimizer
    ```

2.  **Create and activate a virtual environment:**
    ```bash
    python -m venv .venv
    # On Windows
    .\.venv\Scripts\Activate
    # On macOS/Linux
    source .venv/bin/activate
    ```

3.  **Install dependencies:**
    The project uses pre-compiled binaries to avoid local build issues.
    ```bash
    pip install --only-binary :all: -r requirements.txt
    ```

## Model Training

The project includes scripts to train the custom models from scratch.

1.  **Train the NLU Models:**
    This script trains a classifier and a regressor and saves them to `src/services/nlu_service/models/`.
    ```bash
    python -m src.services.nlu_service.train
    ```

2.  **Train the Optimizer Model:**
    This script fine-tunes a T5 model and saves it to `src/services/optimization_service/models/`.
    ```bash
    python -m src.services.optimization_service.training.train_optimizer_model
    ```
    *(Note: The optimizer training script has been corrected to use a simple PyTorch loop, the filename might still be `train_optimizer_model.py` but the logic is updated.)*

## Running the Application

To run the full application, you need to start all three services in separate terminals.

1.  **Start the NLU Service (Terminal 1):**
    ```bash
    uvicorn src.services.nlu_service.main:app --port 8001
    ```

2.  **Start the Optimization Service (Terminal 2):**
    ```bash
    uvicorn src.services.optimization_service.main:app --port 8002
    ```

3.  **Start the API Gateway (Terminal 3):**
    ```bash
    uvicorn src.services.api_gateway.main:app --port 8000
    ```

## How to Use

Once all services are running, you can access the interactive API documentation in your browser at:

**[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)**

From there, you can use the `POST /optimize` endpoint to send prompts and see the optimized results in real-time.
