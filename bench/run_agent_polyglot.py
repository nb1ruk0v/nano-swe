"""Гоняет агента nano-swe на Python-задачах aider polyglot и считает pass_rate.

Для каждой задачи: копируем её в рабочую папку, ПРЯЧЕМ эталон (.meta) и тест (чтобы агент не
списал — как в aider), даём агенту условие + стаб решения, он правит файл(ы) через bash, затем
возвращаем тест и гоняем pytest. Метрика pass_rate сравнима с aider-референсом (те же 34 задачи, 1 попытка).

Запуск:
  .venv/bin/python bench/run_agent_polyglot.py --model gemma4-31b-ctx32k --limit 2
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from openai import OpenAI  # noqa: E402

from agent import Agent  # noqa: E402
from model import make_chat  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
EXERCISES_DEFAULT = (
    REPO.parent / "aider-bench/aider/tmp.benchmarks/polyglot-benchmark/python/exercises/practice"
)

INSTRUCTION = """\
Задача Exercism. Реализуй решение в файле(ах): {sol}. Файлы уже лежат в текущей директории со стабами (`pass`).
Реализуй функции/классы так, чтобы проходили скрытые тесты. Не меняй заданные имена функций и сигнатуры.
Тестового файла в директории нет — ориентируйся на условие ниже. Когда решение готово — ответь DONE.

УСЛОВИЕ:
{instr}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1"))
    ap.add_argument("--limit", type=int, default=0, help="0 = все задачи")
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--exercises-dir", default=str(EXERCISES_DEFAULT))
    ap.add_argument("--out", default=None)
    ap.add_argument("--work", default=str(REPO / "scratchpad_agent_polyglot"))
    ap.add_argument("--log-dir", default=str(REPO / "results" / "agent_logs"))
    ap.add_argument("--tag", default="", help="суффикс имён файлов (для A/B прогонов)")
    ap.add_argument("--append-file", default=None, help="файл с добавкой к системному промпту")
    args = ap.parse_args()

    safe_model = args.model.replace(":", "_").replace("/", "_") + args.tag
    out = Path(args.out or REPO / "results" / f"nano_swe_polyglot_{safe_model}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    work_base = Path(args.work)
    work_base.mkdir(parents=True, exist_ok=True)

    import agent as agent_mod
    from rich.console import Console

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"nano_swe_polyglot_{safe_model}.log"
    # markup=False: вывод модели/команд может содержать [..] — иначе rich падает MarkupError и роняет агента
    agent_mod.console = Console(file=open(log_path, "w"), width=120, force_terminal=False, markup=False)
    print(f"Лог работы агента: {log_path}")

    system_prompt = agent_mod.SYSTEM_PROMPT
    if args.append_file:
        system_prompt = system_prompt + "\n\n" + Path(args.append_file).read_text()
        print(f"Добавка к промпту из: {args.append_file}")

    chat = make_chat(client=OpenAI(base_url=args.base_url, api_key="ollama"), model_name=args.model)

    ex_root = Path(args.exercises_dir)
    exercises = sorted(p.name for p in ex_root.iterdir() if (p / ".meta" / "config.json").exists())
    if args.limit:
        exercises = exercises[: args.limit]

    out.write_text("exercise,passed\n")
    passed_n = 0
    for i, name in enumerate(exercises, 1):
        wdir = work_base / name
        if wdir.exists():
            shutil.rmtree(wdir)
        shutil.copytree(ex_root / name, wdir)

        cfg = json.loads((wdir / ".meta" / "config.json").read_text())["files"]
        sol_files = cfg["solution"]
        test_files = cfg["test"]

        instr = (wdir / ".docs" / "instructions.md").read_text()
        append = wdir / ".docs" / "instructions.append.md"
        if append.exists():
            instr += "\n\n" + append.read_text()

        # прячем эталон и тесты от агента
        stash = {tf: (wdir / tf).read_text() for tf in test_files}
        for tf in test_files:
            (wdir / tf).unlink()
        shutil.rmtree(wdir / ".meta", ignore_errors=True)

        try:
            prev = os.getcwd()
            os.chdir(wdir)
            Agent(chat=chat, max_steps=args.max_steps, system_prompt=system_prompt).run(
                INSTRUCTION.format(sol=", ".join(sol_files), instr=instr)
            )
        except Exception:
            print(f"[{i}/{len(exercises)}] {name} ОШИБКА:\n{traceback.format_exc()}")
        finally:
            os.chdir(prev)

        # возвращаем тесты и скорим
        for tf, content in stash.items():
            (wdir / tf).write_text(content)
        try:
            res = subprocess.run(
                [sys.executable, "-m", "pytest", *test_files, "-q"],
                cwd=wdir,
                capture_output=True,
                text=True,
                timeout=90,
            )
            ok = res.returncode == 0
        except Exception:
            ok = False
        passed_n += int(ok)
        with out.open("a") as f:
            f.write(f"{name},{int(ok)}\n")
        print(f"[{i}/{len(exercises)}] {name}: {'PASS' if ok else 'FAIL'}")

    n = len(exercises)
    print(f"\nИтог {args.model}: pass_rate = {passed_n}/{n} = {passed_n / n * 100:.1f}%")
    print(f"CSV: {out}")


if __name__ == "__main__":
    main()
