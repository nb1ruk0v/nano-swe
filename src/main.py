import os

from dotenv import load_dotenv
from openai import OpenAI

from agent import Agent
from model import make_chat

load_dotenv()

llm = make_chat(
    # base_url и api_key берутся из окружения (.env: OPENAI_BASE_URL / OPENAI_API_KEY)
    client=OpenAI(base_url=os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1")),
    model_name=os.getenv("MODEL_NAME", "nemotron3:33b-ctx32k"),
)
agent = Agent(chat=llm)

agent.run(
    command="""
        Прочитай src/agent.py. и предложи вариант улучшение промпта.
        Результат запиши в файл prompt_nm.txt"
    """
)
