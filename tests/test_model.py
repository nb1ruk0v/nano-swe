from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

from openai.types.chat import ChatCompletion

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model import make_chat  # noqa: E402


def response(content, *, empty_choices=False):
    return ChatCompletion.model_validate({
        "id": "test", "object": "chat.completion", "created": 0, "model": "test",
        "choices": [] if empty_choices else [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}
        ],
    })


class ModelRetryTests(unittest.TestCase):
    @patch("model.sleep")
    def test_empty_responses_retry_same_request_and_step(self, sleep):
        client = Mock()
        client.chat.completions.create.side_effect = [
            response(None), response(""), response(" \n"), response("DONE"), response("DONE"),
        ]
        trace = Mock()
        chat = make_chat("test", client, trace=trace)
        messages = [{"role": "user", "content": "task"}]
        self.assertEqual(chat(messages), "DONE")
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [2, 4, 8])
        calls = client.chat.completions.create.call_args_list
        self.assertTrue(all(call == calls[0] for call in calls))
        self.assertEqual(chat(messages), "DONE")
        requests = [call.kwargs for call in trace.call_args_list if call.args[0] == "model_request"]
        self.assertEqual([event["step"] for event in requests], [1, 1, 1, 1, 2])
        self.assertEqual([event["attempt"] for event in requests], [1, 2, 3, 4, 1])

    @patch("model.sleep")
    def test_exhaustion_is_bounded_and_logged(self, sleep):
        client = Mock()
        client.chat.completions.create.return_value = response(None, empty_choices=True)
        trace = Mock()
        with self.assertRaisesRegex(RuntimeError, "10 попытках"):
            make_chat("test", client, trace=trace)([])
        self.assertEqual(client.chat.completions.create.call_count, 10)
        self.assertEqual(sleep.call_count, 9)
        self.assertEqual(trace.call_args.args[0], "model_error")

    @patch("model.sleep")
    def test_other_errors_are_not_retried_by_empty_response_handler(self, sleep):
        client = Mock()
        client.chat.completions.create.side_effect = ValueError("invalid request")
        with self.assertRaisesRegex(ValueError, "invalid request"):
            make_chat("test", client)([])
        self.assertEqual(client.chat.completions.create.call_count, 1)
        sleep.assert_not_called()
