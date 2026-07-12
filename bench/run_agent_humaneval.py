"""Гоняет агента nano-swe на задачах HumanEval и пишет решения в формате EvalPlus.

Идея: для каждой задачи кладём сигнатуру+docstring в solution.py во временной папке,
запускаем nano-swe (cwd = эта папка) с заданием «допиши реализацию», затем забираем
содержимое solution.py как решение. Полученный jsonl скорится тем же evalplus.evaluate
--samples, что и «модель сама», поэтому числа напрямую сравнимы.

Запуск:
  .venv/bin/python bench/run_agent_humaneval.py --model gemma4-31b-ctx32k --limit 2
Оценка результата:
  .venv/bin/evalplus.evaluate --dataset humaneval --samples <out.jsonl>
"""

import argparse
import json
import os
import shutil
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from openai import OpenAI  # noqa: E402

from agent import Agent  # noqa: E402
from model import make_chat  # noqa: E402
from evalplus.data import get_human_eval_plus  # noqa: E402

REPO = Path(__file__).resolve().parent.parent

INSTRUCTION = """\
В текущей директории есть файл solution.py с сигнатурой и docstring функции `{ep}` (нужные импорты уже есть).
Допиши ТЕЛО функции прямо в solution.py, чтобы она работала корректно по описанию в docstring.
Не меняй сигнатуру и не удаляй docstring. При желании проверь решение, запустив python.
Когда solution.py содержит полную рабочую функцию — ответь DONE.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1"))
    ap.add_argument("--limit", type=int, default=0, help="0 = все 164 задачи")
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--out", default=None)
    ap.add_argument("--work", default=str(REPO / "scratchpad_agent_humaneval"))
    ap.add_argument(
        "--log-dir",
        default=str(REPO / "results" / "agent_logs"),
        help="куда писать пошаговый лог агента (отдельный файл на модель)",
    )
    ap.add_argument("--tag", default="", help="суффикс имён файлов (для A/B прогонов)")
    ap.add_argument("--append-file", default=None, help="файл с добавкой к системному промпту")
    ap.add_argument("--num-ctx", type=int, default=262144, help="размер контекста (KV-кэш); режь для карт с малой VRAM")
    ap.add_argument("--num-shards", type=int, default=1, help="на сколько машин шардить задачи")
    ap.add_argument("--shard", type=int, default=0, help="индекс шарда [0..num_shards-1]")
    args = ap.parse_args()

    safe_model = args.model.replace(":", "_").replace("/", "_") + args.tag
    out = Path(args.out or REPO / "results" / f"nano_swe_humaneval_{safe_model}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    work_base = Path(args.work)
    work_base.mkdir(parents=True, exist_ok=True)

    # пошаговую работу агента пишем в отдельный файл на модель (stdout оставляем под прогресс)
    import agent as agent_mod
    from rich.console import Console

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"nano_swe_humaneval_{safe_model}.log"
    agent_mod.console = Console(file=open(log_path, "w"), width=120, force_terminal=False, markup=False)
    print(f"Лог работы агента: {log_path}")

    system_prompt = agent_mod.SYSTEM_PROMPT
    if args.append_file:
        system_prompt = system_prompt + "\n\n" + Path(args.append_file).read_text()
        print(f"Добавка к промпту из: {args.append_file}")

    chat = make_chat(
        client=OpenAI(base_url=args.base_url, api_key="ollama"),
        model_name=args.model,
        num_ctx=args.num_ctx,
    )

    tasks = get_human_eval_plus()
    items = list(tasks.items())
    if args.num_shards > 1:
        items = items[args.shard :: args.num_shards]  # stride-шард: балансирует сложность между машинами
    if args.limit:
        items = items[: args.limit]

    if out.exists():
        out.unlink()  # чистый старт

    for i, (task_id, t) in enumerate(items, 1):
        ep = t["entry_point"]
        wdir = work_base / task_id.replace("/", "_")
        if wdir.exists():
            shutil.rmtree(wdir)
        wdir.mkdir(parents=True)
        (wdir / "solution.py").write_text(t["prompt"])

        prev = os.getcwd()
        solution = ""
        try:
            os.chdir(wdir)
            Agent(chat=chat, max_steps=args.max_steps, system_prompt=system_prompt).run(
                INSTRUCTION.format(ep=ep)
            )
        except Exception:
            print(f"[{i}/{len(items)}] {task_id} ОШИБКА:\n{traceback.format_exc()}")
        finally:
            os.chdir(prev)
            sol_file = wdir / "solution.py"
            solution = sol_file.read_text() if sol_file.exists() else ""

        with out.open("a") as f:
            f.write(json.dumps({"task_id": task_id, "solution": solution}) + "\n")
        print(f"[{i}/{len(items)}] {task_id}: записано {len(solution)} симв.")

    print(f"\nГотово. Решения: {out}\nСкоринг: .venv/bin/evalplus.evaluate --dataset humaneval --samples {out}")


if __name__ == "__main__":
    main()
