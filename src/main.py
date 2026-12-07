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
    task.add_argument("--prompt-file", type=Path, help="Файл с текством задачи")
    parser.add_argument("--trace-file", type=Path, help="Append requests, responses and command results as JSONL")
    parser.add_argument("--cycles", type=int, default=None, help="Сколько циклов выполнить (по умолчанию все из конфига)")
    return parser.parse_args()


def build_agent(cfg: dict, trace_name: str, client: OpenAI, trace: TraceWriter | None) -> Agent:
    t = partial(trace, agent=trace_name) if trace else None
    chat = make_chat(
        client=client,
        model_name=cfg["model"],
        max_tokens=cfg["max_tokens"],
        reasoning_effort=cfg["reasoning_effort"],
        trace=t,
    )
    return Agent(chat=chat, role_prompt=cfg["role_prompt"], max_steps=cfg["max_steps"], trace=t)


def run_stage(name: str, cfg: dict, prompt: str, client: OpenAI, trace: TraceWriter | None) -> None:
    agent = build_agent(cfg, name, client, trace)
    if not agent.run(command=prompt):
        raise SystemExit(f"{name} исчерпал лимит шагов")
    gate = cfg.get("gate_file")
    if gate and run(f"test -f {gate} && test -s {gate}").returncode:
        raise SystemExit(f"{name} завершился без непустого файла {gate}")


def main() -> None:
    args = parse_args()
    load_dotenv()
    config_path = Path(__file__).resolve().parent.parent / "agents.toml"
    with config_path.open("rb") as file:
        config = tomllib.load(file)

    prompt = args.prompt if args.prompt is not None else args.prompt_file.read_text(encoding="utf-8")
    if not prompt.strip():
        raise SystemExit("Текст задачи не должен быть пустым")

    cycles = config["cycles"]
    if args.cycles is not None:
        if args.cycles < 1 or args.cycles > len(cycles):
            raise SystemExit(f"--cycles должен быть от 1 до {len(cycles)}")
        cycles = cycles[:args.cycles]

    trace = TraceWriter(args.trace_file) if args.trace_file else None
    if trace:
        stages = [
            {name: {key: cycle[name][key] for key in ("model", "max_steps")} for name in ("planner", "executor")}
            for cycle in cycles
        ]
        models = sorted({stage[role]["model"] for stage in stages for role in stage})
        config_summary = {
            "architecture": "planner_executor",
            "iterations": len(stages),
            "model": models[0] if len(models) == 1 else models,
        }
        for role in ("planner", "executor"):
            budgets = [stage[role]["max_steps"] for stage in stages]
            config_summary[f"{role}_steps"] = budgets[0] if len(set(budgets)) == 1 else budgets
        if len(models) > 1:
            config_summary["stages"] = stages
        trace("run_config", config=config_summary)
    client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL"))

    for i, cycle in enumerate(cycles, start=1):
        run_stage(f"planner{i}", cycle["planner"], prompt, client, trace)
        run_stage(f"executor{i}", cycle["executor"], prompt, client, trace)


if __name__ == "__main__":
    main()
