#Step1 : Setup Pydantic Model (Schema Validation)
from pydantic import BaseModel, Field
from typing import List

class RequestState(BaseModel):
    model_name: str = Field(description="Model name")
    model_provider: str = Field(description="Model provider")
    system_prompt: str = Field(description="System prompt")
    messages: List[str] = Field(description="List of messages")
    allow_search: bool = Field(description="Allow search")
    

# Step2 : Setup AI Agent from FrontEnd Request

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from ai_agent import get_response_from_ai_agent

app = FastAPI(title="LangGraph AI Agent", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED_MODELS_NAMES = ["llama3.3-70b-8192", "mixtral-8x7b-32768", "llama-3.3-70b-versatile", "gpt-4o-mini"]

@app.post("/chat")
async def chat_endpoint(request: RequestState):
    """
    API endpoint to intract with the chatbot using LangGraph and search tools.
    It dynamically selects the model specified in the request.
    """
    if request.model_name not in ALLOWED_MODELS_NAMES:
        return {"error": "Model not allowed"}
    
    ## create AI agent and get response from it!
    response = get_response_from_ai_agent(
        llm_id=request.model_name,
        query=request.messages[-1],
        allow_search=request.allow_search,
        system_prompt=request.system_prompt,
        provider=request.model_provider
    )
    return response

# Step3 : Run app & Explore Swagger UI Docs

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)