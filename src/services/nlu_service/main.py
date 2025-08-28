from fastapi import FastAPI
from pydantic import BaseModel

# Pydantic models define the structure of your request data
class PromptRequest(BaseModel):
    prompt_text: str

app = FastAPI(title="NLU Service")

@app.post("/analyze")
def analyze_prompt(request: PromptRequest):
    """
    A stubbed endpoint that mimics prompt analysis.
    In the future, this will use a real NLP model.
    """
    # Fake analysis logic
    quality_score = len(request.prompt_text) / 100.0  # e.g., longer prompts are better
    task_type = "unknown"
    if "code" in request.prompt_text.lower():
        task_type = "coding"
    elif "write" in request.prompt_text.lower():
        task_type = "creative_writing"
    
    return {
        "original_prompt": request.prompt_text,
        "task_type": task_type,
        "quality_score": min(quality_score, 1.0), # Cap score at 1.0
        "analysis_complete": True
    }