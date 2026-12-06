import os
import argparse
import tomllib
from functools import partial
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from agent import Agent
from environment import run
from model import make_chat
from tracing import TraceWriter


def parse_args():
    parser = argparse.ArgumentParser()
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--prompt", help="текст задачи")
    task.add_argument('--prompt-file', type=Path, help="Файл с текством задачи")
    parser.add_argument("--trace-file", type=Path, help="Append requests, responses and command results as JSONL")
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    load_dotenv()
    config_path = Path(__file__).resolve().parent.parent / "agents.toml"
    with config_path.open("rb") as file:
        config = tomllib.load(file)
    
    prompt = (args.prompt if args.prompt is not None else args.prompt_file.read_text(encoding="utf-8"))
    if not prompt.strip():
        raise SystemExit("Текст задачи не должен быть пустым")
    
    trace = TraceWriter(args.trace_file) if args.trace_file else None
    planner_trace = partial(trace, agent="planner") if trace else None
    executor_trace = partial(trace, agent="executor") if trace else None
    planner = config['planner']
    executor = config['executor']
    
    llm_planner = make_chat(
        client=OpenAI(base_url=os.getenv("OPENAI_BASE_URL")),
        model_name=planner['model'],
        max_tokens=planner['max_tokens'],
        reasoning_effort=planner['reasoning_effort'],
        trace=planner_trace,
    )
    agent = Agent(chat=llm_planner, role_prompt=planner['role_prompt'], max_steps=planner['max_steps'], trace=planner_trace)
    if not agent.run(command=prompt):
        raise SystemExit("Planner исчерпал лимит шагов")
    if run("test -f /workspace/research_plan.md && test -s /workspace/research_plan.md").returncode:
        raise SystemExit("Planner завершился без непустого файла research_plan.md")

    llm_executor = make_chat(
        client=OpenAI(base_url=os.getenv("OPENAI_BASE_URL")),
        model_name=executor['model'],
        max_tokens=executor['max_tokens'],
        reasoning_effort=executor['reasoning_effort'],
        trace=executor_trace,
    )
    agent = Agent(chat=llm_executor, role_prompt=executor['role_prompt'], max_steps=executor['max_steps'], trace=executor_trace)
    if not agent.run(command=prompt):
        raise SystemExit("Executor исчерпал лимит шагов")
    
    

if __name__ == "__main__":
    main()
