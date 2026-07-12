from collections.abc import Callable

from openai.types.chat import (
    ChatCompletionMessageParam,
)
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule

from environment import run

console = Console()

SYSTEM_PROMPT = """
                    Ты — агент с доступом к bash-терминалу. Решаешь задачу пошагово: одна команда за шаг.

                    ФОРМАТ ОТВЕТА (строго):
                    - Пока задача не выполнена, твой ответ — РОВНО ОДИН блок ```bash ... ``` и НИЧЕГО вне него:
                    ни одной строки текста до или после блока.
                    - Внутри блока — одна команда или цепочка через && / ||.
                    - Любые рассуждения и заметки оформляй ТОЛЬКО как комментарии (# ...) внутри этого же блока.
                    - Когда задача полностью выполнена и проверена — ответь ровно одним словом: DONE
                    (без блока, без кавычек, без текста вокруг).

                    РАБОТА:
                    - После каждой команды придёт exit code, stdout, stderr. Если exit code ≠ 0 —
                    разбери stderr и исправься на следующем шаге.
                    - Перед DONE проверь результат (например, наличие и содержимое созданного файла).

                    ЭКОНОМИЯ РЕСУРСОВ (обязательно):
                    - Читай конкретные нужные файлы (`cat src/agent.py`), а
                    избегай `cat *`, рекурсивного обхода и вывода больших файлов целиком.
                    - Никогда не пиши вывод в файл, который сам же читаешь
"""


class Agent:
    def __init__(self, chat: Callable, max_steps: int = 50, system_prompt: str | None = None) -> None:
        self.max_steps = max_steps
        self.chat = chat
        self.msgs: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": system_prompt or SYSTEM_PROMPT}
        ]

    def _is_done(self, response: str) -> bool:
        return response.strip() == "DONE"

    def _add_msg(self, role: str, content: str):
        msg: ChatCompletionMessageParam = {"role": role, "content": content}
        self.msgs.append(msg)

    def run(self, command: str):
        self._add_msg("user", command)
        console.print(Panel(command, title="Command", border_style="cyan"))

        for step in range(self.max_steps):
            action = self.chat(self.msgs)
            self._add_msg("assistant", action)

            if self._is_done(action):
                console.print(Panel(f"Task done in {step} steps", style="green"))
                break

            console.print(Rule(f"Шаг {step + 1}", style="dim"))
            console.print(Markdown(action))  # bash-блок с подсветкой

            output = run(action)
            obs = f"exit code: {output.returncode}\nstdout:\n{output.stdout}\nstderr:\n{output.stderr}"
            console.print(
                Panel(
                    obs,
                    title=f"exit {output.returncode}",
                    border_style="red" if output.returncode else "green",
                )
            )
            self._add_msg("user", obs)
        else:
            console.print(Panel("Max steps exceeded", style="red"))
