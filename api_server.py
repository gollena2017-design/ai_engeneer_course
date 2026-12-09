"""
API Server — FastAPI-застосунок із чат-ендпоінтом та історією переписки.
Історія зберігається у пам'яті (fake_db), доступ захищений API Key у заголовку X-API-Key.
"""

import os
import sys
from typing import Dict, List

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Security, status
from fastapi.security import APIKeyHeader
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

# Завантажуємо змінні середовища
load_dotenv()

OPENROUTER_KEY = os.environ.get("OPENROUTER_API_KEY")
if not OPENROUTER_KEY:
    sys.exit("Помилка: OPENROUTER_API_KEY не знайдено у .env")

# langchain-openai під капотом шукає OPENAI_API_KEY
os.environ["OPENAI_API_KEY"] = OPENROUTER_KEY

# Ключ для захисту наших ендпоінтів (передається у заголовку X-API-Key)
APP_API_KEY = os.environ.get("APP_API_KEY", "demo-secret-key")

# 3) Імітація бази даних: ключ — user_id, значення — історія повідомлень
fake_db: Dict[str, List[dict]] = {}

app = FastAPI(
    title="Chat API",
    description="Демо-чат із пам'яттю та захистом через X-API-Key",
    version="1.0.0",
)

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_api_key(api_key: str | None = Security(api_key_header)) -> str:
    """Перевіряє API Key із заголовка X-API-Key."""
    if api_key != APP_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API Key",
        )
    return api_key


class ChatRequest(BaseModel):
    user_id: str
    message: str


class ChatResponse(BaseModel):
    response: str


llm = ChatOpenAI(
    base_url="https://openrouter.ai/api/v1",
    model="deepseek/deepseek-chat",
    temperature=0.7,
)

SYSTEM_PROMPT = (
    "Ти — дружній та корисний AI-асистент. Відповідай українською мовою, "
    "коротко і по суті, враховуючи попередню історію розмови."
)


def history_to_messages(history: List[dict]) -> List:
    """Перетворює збережену історію у список повідомлень LangChain."""
    messages = [SystemMessage(content=SYSTEM_PROMPT)]
    for entry in history:
        if entry["role"] == "user":
            messages.append(HumanMessage(content=entry["content"]))
        elif entry["role"] == "assistant":
            messages.append(AIMessage(content=entry["content"]))
    return messages


# 4) Ендпоінт POST /chat
@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, _: str = Depends(verify_api_key)) -> ChatResponse:
    # Дістаємо попередню історію користувача (якщо є)
    history = fake_db.get(request.user_id, [])

    messages = history_to_messages(history)
    messages.append(HumanMessage(content=request.message))

    try:
        ai_message = llm.invoke(messages)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM error: {exc}")

    answer = ai_message.content

    # Зберігаємо нове повідомлення та відповідь
    history.append({"role": "user", "content": request.message})
    history.append({"role": "assistant", "content": answer})
    fake_db[request.user_id] = history

    return ChatResponse(response=answer)


# 5) Ендпоінт GET /history/{user_id}
@app.get("/history/{user_id}")
def get_history(user_id: str, _: str = Depends(verify_api_key)):
    if user_id not in fake_db or not fake_db[user_id]:
        raise HTTPException(status_code=404, detail="User history not found")
    return {"user_id": user_id, "history": fake_db[user_id]}
