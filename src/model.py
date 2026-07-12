from collections.abc import Callable

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam


def make_chat(
    model_name: str, client: OpenAI, num_ctx: int = 262144
) -> Callable[[list[ChatCompletionMessageParam]], str]:
    def chat(messages: list[ChatCompletionMessageParam]) -> str:
        completion = client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=0.2,
            max_tokens=8192,
            extra_body={"options": {"num_ctx": num_ctx}},
        )
        content = completion.choices[0].message.content
        if content is None:
            raise RuntimeError("Модель вернула пустой ответ")
        return content

    return chat
