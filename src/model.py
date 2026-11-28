from collections.abc import Callable

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam


def make_chat(model_name: str, client: OpenAI, trace: Callable | None = None) -> Callable[[list[ChatCompletionMessageParam]], str]:
    step = 0

    def chat(messages: list[ChatCompletionMessageParam]) -> str:
        nonlocal step
        step += 1
        request = dict(model=model_name, messages=messages, temperature=0.2, max_tokens=8192)
        if trace:
            trace("model_request", step=step, request=request)
        try:
            completion = client.chat.completions.create(**request)
        except Exception as exc:
            if trace:
                trace("model_error", step=step, error_type=type(exc).__name__, error=str(exc))
            raise
        if trace:
            trace("model_response", step=step, response=completion.model_dump(mode="json"))
        content = completion.choices[0].message.content
        if content is None:
            raise RuntimeError("Модель вернула пустой ответ")
        return content

    return chat
