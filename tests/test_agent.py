from pathlib import Path
from subprocess import CompletedProcess
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agent import Agent, ProtocolError, parse_action  # noqa: E402


MALFORMED_REPLY = "```bash\npwd; ls -la | head -50</parameter>"


class ActionParserTests(unittest.TestCase):
    def test_accepts_done_and_preserves_command_text(self):
        command = "  printf '%s\\n' '```' '</parameter>'\n\n"
        self.assertEqual(parse_action(" \nDONE\n"), ("DONE", None))
        self.assertEqual(parse_action(f"```bash\n{command}```"), ("BASH", command))

    def test_rejects_replies_outside_the_protocol(self):
        block = "```bash\necho ok\n```"
        for reply in (
            MALFORMED_REPLY,
            "echo ok",
            "```bash\n\n```",
            "DONE\nMore text",
            f"Before\n{block}",
            f"{block}\nAfter",
            f"{block}\n{block}",
        ):
            with self.subTest(reply=reply), self.assertRaises(ProtocolError):
                parse_action(reply)


class AgentProtocolTests(unittest.TestCase):
    @patch("agent.console")
    @patch("agent.run")
    def test_reprompts_without_adding_invalid_reply_to_history(self, run, _console):
        command = "echo ok\n"
        valid_reply = f"```bash\n{command}```"
        chat = Mock(side_effect=[MALFORMED_REPLY, MALFORMED_REPLY, valid_reply, MALFORMED_REPLY, "DONE"])
        trace = Mock()
        run.return_value = CompletedProcess([command], 0, stdout="ok\n", stderr="")

        agent = Agent(chat=chat, max_steps=5, trace=trace)
        self.assertTrue(agent.run("task"))

        run.assert_called_once_with(command)
        requests = [call.args[0] for call in chat.call_args_list]
        self.assertEqual(len(requests), 5)
        for step in (2, 3, 5):
            self.assertIn("Верни один закрытый блок bash или DONE", requests[step - 1][-1]["content"])
        self.assertNotIn("Предыдущий ответ", requests[3][-1]["content"])
        self.assertTrue(all(msg["content"] != MALFORMED_REPLY for request in requests for msg in request))
        self.assertEqual([msg["content"] for msg in agent.msgs if msg["role"] == "assistant"], [valid_reply, "DONE"])
        errors = [call.kwargs for call in trace.call_args_list if call.args == ("protocol_error",)]
        self.assertEqual([error["step"] for error in errors], [1, 2, 4])
        self.assertEqual([error["consecutive_errors"] for error in errors], [1, 2, 1])
        self.assertEqual([error["response"] for error in errors], [MALFORMED_REPLY] * 3)

    @patch("agent.console")
    @patch("agent.run")
    def test_stops_after_three_consecutive_format_errors(self, run, _console):
        chat = Mock(side_effect=[MALFORMED_REPLY] * 3 + ["DONE"])

        with self.assertRaisesRegex(ProtocolError, "трижды подряд"):
            Agent(chat=chat, max_steps=4).run("task")

        self.assertEqual(chat.call_count, 3)
        run.assert_not_called()

    @patch("agent.console")
    @patch("agent.run")
    def test_format_retries_respect_step_budget(self, run, _console):
        chat = Mock(side_effect=[MALFORMED_REPLY, MALFORMED_REPLY, "DONE"])

        self.assertFalse(Agent(chat=chat, max_steps=2).run("task"))

        self.assertEqual(chat.call_count, 2)
        run.assert_not_called()
