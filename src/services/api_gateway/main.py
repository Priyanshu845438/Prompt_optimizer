from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import requests # Import the requests library

# Define the data model for the incoming request
class UserRequest(BaseModel):
    prompt: str

app = FastAPI(title="Prompt Optimizer API Gateway")

# Define the URLs for our internal microservices
# These are the addresses we will use to communicate between services on our local machine.
NLU_SERVICE_URL = "http://127.0.0.1:8001/analyze"
OPTIMIZATION_SERVICE_URL = "http://127.0.0.1:8002/rewrite"

@app.get("/")
def read_root():
    return {"message": "Welcome to the Prompt Optimizer API Gateway"}

@app.post("/optimize")
def optimize_prompt(request: UserRequest):
    """
    This endpoint orchestrates the entire prompt optimization flow.
    1. Receives user prompt.
    2. Sends it to the NLU Service for analysis.
    3. Sends the original prompt + analysis to the Optimization Service.
    4. Returns the final, structured response to the user.
    """
    try:
        # Step 1: Call the NLU Service
        nlu_payload = {"prompt_text": request.prompt}
        nlu_response = requests.post(NLU_SERVICE_URL, json=nlu_payload)
        nlu_response.raise_for_status()  # Raises an exception for bad status codes (4xx or 5xx)
        nlu_data = nlu_response.json()

        # Step 2: Call the Optimization Service
        optimization_payload = {
            "original_prompt": nlu_data["original_prompt"],
            "task_type": nlu_data["task_type"],
            "quality_score": nlu_data["quality_score"]
        }
        opt_response = requests.post(OPTIMIZATION_SERVICE_URL, json=optimization_payload)
        opt_response.raise_for_status()
        opt_data = opt_response.json()

        # Step 3: Assemble the final response for the user
        final_response = {
            "original_prompt": {
                "text": request.prompt,
                "quality_score_from_nlu": nlu_data["quality_score"]
            },
            "optimized_prompt": opt_data["optimized_prompt"],
            "improvements_made": opt_data["improvements_made"],
            "confidence_score": opt_data["confidence_score"]
        }
        return final_response

    except requests.exceptions.RequestException as e:
        # This is a crucial error handling block. If any of our internal services
        # are down or return an error, we catch it and return a clean error
        # message to the user.
        raise HTTPException(status_code=503, detail=f"An internal service is unavailable: {e}")