from fastapi import FastAPI
from pydantic import BaseModel

class RewriteRequest(BaseModel):
    original_prompt: str
    task_type: str # This service will use the analysis from the NLU service
    quality_score: float

app = FastAPI(title="Optimization Service")

@app.post("/rewrite")
def rewrite_prompt(request: RewriteRequest):
    """
    A stubbed endpoint that mimics prompt optimization.
    In the future, this will use a real RL model.
    """
    optimized_text = request.original_prompt
    improvements = []

    # Fake optimization logic based on NLU analysis
    if request.task_type == "coding" and request.quality_score < 0.5:
        optimized_text += "\nPlease write this as an efficient and well-documented Python function."
        improvements.append("added_specificity_for_coding")
    
    if len(request.original_prompt) < 20:
        optimized_text += "\nExpand on this request with more detail."
        improvements.append("requested_more_detail")

    return {
        "optimized_prompt": {
            "text": optimized_text
        },
        "improvements_made": improvements,
        "confidence_score": 0.85 # Hardcoded for now
    }