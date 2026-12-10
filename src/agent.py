import re
from collections.abc import Callable
from time import perf_counter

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
                    
                    ПРАВИЛА ВЫПОЛНЕНЕНИЯ ДЛИННЫХ КОМАНД:

                    - Runtime самостоятельно ожидает завершения команды.
                    - Запускай обучение и другие длительные вычисления синхронно.
                    - Не используй `sleep`, `nohup`, фоновый запуск через `&` и циклы опроса состояния процессов.
                    - Длительность выполнения команды не влияет на количество оставшихся шагов.
                    - Анализируй результат после завершения процесса.
                    - При использовании shell pipelines включай `set -o pipefail`, чтобы ошибки выполняемых программ не маскировались успешным завершением `tail` или других команд.

                    ЭКОНОМИЯ РЕСУРСОВ:
                    - Избегай вывода больших датасетов, объёмных логов и нерелевантных файлов целиком.
                    - Читай бинарные артефакты библиотекой для их формата и выводи только нужные метаданные или значения. Для .npy используй numpy.load(..., allow_pickle=False).
                    - Небольшие релевантные файлы с инструкциями, документацией, исходным кодом, индексами и знаниями читай целиком, если их содержание необходимо для принятия решений.
                    - Используй head, tail и другие способы частичного чтения для предварительного знакомства с большими файлами. Не делай окончательных выводов на основании неполного содержимого, если пропущенная информация может повлиять на решение.
                    - Не экономь контекст в ущерб качеству исследования и выполнения задачи.
                    - Никогда не пиши вывод в файл, который сам же читаешь.
"""


class ProtocolError(Exception):
    pass


def parse_action(content: str) -> tuple[str, str | None]:
    text = content.strip()
    if text == "DONE":
        return "DONE", None

    header, _, body = text.partition("\n")
    if not re.fullmatch(r"```bash[ \t]*", header):
        raise ProtocolError("Ожидается DONE или блок bash")

    closing = re.search(r"^[ \t]*```[ \t]*$", body, flags=re.MULTILINE)
    if closing is None or closing.end() != len(body):
        raise ProtocolError("Ожидается ровно один закрытый блок bash")

    command = body[:closing.start()]
    if not command.strip():
        raise ProtocolError("Пустая команда")
    return "BASH", command


class Agent:
    def __init__(
        self,
        chat: Callable,
        max_steps: int = 50,
        system_prompt: str | None = None,
        trace: Callable | None = None,
        role_prompt: str = "",
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps должен быть больше нуля")

        self.max_steps = max_steps
        self.chat = chat
        self.trace = trace
        prompt = (
            (system_prompt or SYSTEM_PROMPT)
            + (f"\n\n{role_prompt}" if role_prompt else "")
            + "\n\nЛИМИТ ШАГОВ:\n"
            + f"На задачу разрешено максимум {max_steps} вызовов модели.\n"
            + "Каждый твой ответ, включая DONE, занимает один шаг.\n"
            + "Перед каждым вызовом среда сообщает текущий шаг.\n"
            + "Планируй выполнение и проверку с учётом оставшихся шагов.\n"
            + "Отвечай DONE только если задача действительно выполнена и проверена."
        )
        self.msgs: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": prompt}
        ]

    def _add_msg(self, role: str, content: str):
        msg: ChatCompletionMessageParam = {"role": role, "content": content}
        self.msgs.append(msg)

    def run(self, command: str) -> bool:
        started_at = perf_counter()
        self._add_msg("user", command)
        console.print(Panel(command, title="Command", border_style="cyan"))

        completed = False
        format_errors = 0
        for step in range(1, self.max_steps + 1):
            step_status = (
                f"[Состояние выполнения] Сейчас шаг {step} из {self.max_steps}. "
                f"После текущего останется {self.max_steps - step} шагов."
            )
            if format_errors:
                step_status += " Предыдущий ответ не прошёл проверку формата. Верни один закрытый блок bash или DONE."
            step_message: ChatCompletionMessageParam = {
                "role": "user",
                "content": step_status,
            }
            step_started_at = perf_counter()
            response = self.chat([*self.msgs, step_message])
            try:
                action, shell_command = parse_action(response)
            except ProtocolError as exc:
                format_errors += 1
                if self.trace:
                    self.trace(
                        "protocol_error", step=step, consecutive_errors=format_errors,
                        error=str(exc), response=response,
                    )
                console.print(Panel(f"Шаг {step} · Ошибка формата · {exc}", style="red"))
                if format_errors == 3:
                    raise ProtocolError(f"Модель трижды подряд нарушила формат ответа. {exc}") from exc
                continue

            format_errors = 0
            self._add_msg("assistant", response)

            if action == "DONE":
                elapsed = perf_counter() - step_started_at
                console.print(Panel(f"Шаг {step} · DONE · {elapsed:.2f} с", style="green"))
                completed = True
                break

            console.print(Rule(f"Шаг {step}", style="dim"))
            console.print(Markdown(response))  # bash-блок с подсветкой

            if self.trace:
                self.trace("command_start", step=step, action=response)
            try:
                output = run(shell_command)
            except Exception as exc:
                if self.trace:
                    self.trace("command_error", step=step, error_type=type(exc).__name__, error=str(exc))
                raise
            if self.trace:
                self.trace(
                    "command_result", step=step, command=output.args[-1],
                    exit_code=output.returncode, stdout=output.stdout, stderr=output.stderr,
                )
            obs = f"exit code: {output.returncode}\nstdout:\n{output.stdout}\nstderr:\n{output.stderr}"
            console.print(
                Panel(
                    obs,
                    title=f"exit {output.returncode}",
                    border_style="red" if output.returncode else "green",
                )
            )
            self._add_msg("user", obs)
            elapsed = perf_counter() - step_started_at
            console.print(f"Шаг {step} · {elapsed:.2f} с")
        else:
            console.print(Panel(f"Достигнут лимит в {self.max_steps} шагов", style="red"))

        total = perf_counter() - started_at
        console.print(f"Общее время работы агента · {total:.2f} с")
        return completed
