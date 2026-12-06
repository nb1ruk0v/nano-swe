from collections.abc import Callable
from time import sleep

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam


def make_chat(
    model_name: str,
    client: OpenAI,
    max_tokens: int = 8192,
    reasoning_effort: str = "high",
    trace: Callable | None = None,
) -> Callable[[list[ChatCompletionMessageParam]], str]:
    step = 0

    def chat(messages: list[ChatCompletionMessageParam]) -> str:
        nonlocal step
        step += 1
        request = dict(model=model_name, messages=messages, temperature=0.2, max_tokens=max_tokens, reasoning_effort=reasoning_effort)
        max_attempts = 10
        for attempt in range(1, max_attempts + 1):
            if trace:
                trace("model_request", step=step, attempt=attempt, request=request)
            try:
                completion = client.chat.completions.create(**request)
            except Exception as exc:
                if trace:
                    trace("model_error", step=step, attempt=attempt, error_type=type(exc).__name__, error=str(exc))
                raise
            if trace:
                trace("model_response", step=step, attempt=attempt, response=completion.model_dump(mode="json"))
            content = completion.choices[0].message.content if completion.choices else None
            if content is not None and content.strip():
                return content

            if attempt == max_attempts:
                error = f"Модель вернула пустой ответ во всех {max_attempts} попытках на шаге {step}"
                if trace:
                    trace("model_error", step=step, attempt=attempt, error_type="RuntimeError", error=error)
                raise RuntimeError(error)

            delay = 2 ** attempt
            print(
                f"Шаг {step}: пустой ответ модели (попытка {attempt}/{max_attempts}). "
                f"Повтор через {delay} с…",
                flush=True,
            )
            if trace:
                trace("model_retry", step=step, attempt=attempt, reason="empty_response", delay_seconds=delay)
            sleep(delay)

    return chat
