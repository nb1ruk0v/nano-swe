import os
import argparse
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from agent import Agent
from model import make_chat


def parse_args():
    parser = argparse.ArgumentParser()
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--prompt", help="текст задачи")
    task.add_argument('--prompt-file', type=Path, help="Файл с текством задачи")
    parser.add_argument("--max-steps", type=int, default=50)
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    load_dotenv()
    
    prompt = (args.prompt if args.prompt is not None else args.prompt_file.read_text(encoding="utf-8"))
    if not prompt.strip():
        raise SystemExit("Текст задачи не должен быть пустым")
    
    llm = make_chat(
        client=OpenAI(base_url=os.getenv("OPENAI_BASE_URL")),
        model_name=os.getenv("MODEL_NAME"),
    )
    agent = Agent(chat=llm, max_steps=args.max_steps)
    agent.run(command=prompt)
    

if __name__ == "__main__":
    main()
