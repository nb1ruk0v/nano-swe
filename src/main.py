from dotenv import load_dotenv
from openai import OpenAI

from agent import Agent
from model import make_chat

load_dotenv()

llm = make_chat(
    client=OpenAI(base_url="http://10.42.6.14:11434/v1"),
    model_name="nemotron3:33b-ctx32k",
)
agent = Agent(chat=llm)

agent.run(
    command="""
        Прочитай src/agent.py. и предложи вариант улучшение промпта.
        Результат запиши в файл prompt_nm.txt"
    """
)
