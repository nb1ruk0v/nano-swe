import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import tomllib
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import environment  # noqa: E402


class EnvironmentTests(unittest.TestCase):
    def test_missing_container_never_runs_shell(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(subprocess, "run") as run:
            with self.assertRaises(RuntimeError):
                environment.run("echo unsafe")
            run.assert_not_called()

    def test_bash_command_is_passed_as_one_argument(self):
        command = "  printf '%s\\n' '$HOME ```'\n"
        with patch.dict(os.environ, {"NANO_SWE_CONTAINER": "test-box"}):
            with patch.object(subprocess, "run") as run:
                environment.run(command)
                args, kwargs = run.call_args
                self.assertEqual(args[0][-1], command)
                self.assertEqual(args[0][:2], ["docker", "exec"])
                self.assertFalse(kwargs.get("shell", False))

    def test_command_timeout_reaches_container_and_host(self):
        with patch.dict(os.environ, {"NANO_SWE_CONTAINER": "test-box", "NANO_SWE_COMMAND_TIMEOUT": "3600"}):
            with patch.object(subprocess, "run") as run:
                environment.run("sleep 300")
                args, kwargs = run.call_args
                self.assertIn("3600s", args[0])
                self.assertEqual(kwargs["timeout"], 3615)

    def test_command_output_escapes_invalid_utf8_in_both_streams(self):
        child = [
            sys.executable,
            "-c",
            "import sys\n"
            "sys.stdout.buffer.write('Отчёт\\n'.encode('utf-8') + b'\\x93NUMPY')\n"
            "sys.stderr.buffer.write(b'warning: \\xff\\n')\n"
            "sys.exit(7)\n",
        ]
        run_process = subprocess.run

        def run_test_child(_args, **kwargs):
            return run_process(child, **kwargs)

        with patch.dict(os.environ, {"NANO_SWE_CONTAINER": "test-box"}):
            with patch.object(subprocess, "run", side_effect=run_test_child):
                result = environment.run("cat ens_best_name.npy")

        self.assertEqual(result.returncode, 7)
        self.assertEqual(result.stdout, "Отчёт\n\\x93NUMPY")
        self.assertEqual(result.stderr, "warning: \\xff\n")


@unittest.skipUnless(os.getenv("RUN_DOCKER_TESTS") == "1", "Requires Docker and built sandbox image")
class ContainerIntegrationTests(unittest.TestCase):
    def test_launcher_logs_exports_and_cleans_up(self):
        with (REPO / "agents.toml").open("rb") as file:
            config = tomllib.load(file)
        iterations = config["iterations"]
        plan_calls = {1: "research_plan.md"}
        plan_calls.update({3 * i - 1: f"research_plan_v{i}.md" for i in range(2, iterations + 1)})

        class Handler(BaseHTTPRequestHandler):
            calls = 0
            requests = []

            def do_POST(self):
                Handler.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                Handler.calls += 1
                # The command checks isolation as well as writable copied files.
                content = (
                    "```bash\n"
                    "test $(id -u) = 10001 && "
                    'test -z "$OPENAI_API_KEY" && '
                    "test ! -e /var/run/docker.sock && "
                    "test ! -e /host-marker && "
                    "! touch /root-write 2>/dev/null && "
                    "test $(cat /knowledge/reference.txt) = reference && "
                    "! touch /knowledge/new-file 2>/dev/null && "
                    "! sh -c 'echo changed > /knowledge/reference.txt' 2>/dev/null && "
                    "printf 'updated\\n' >> input.txt && "
                    "printf 'sandbox-ok\\n' | tee result.txt\n```"
                    if Handler.calls == 3
                    else "DONE"
                )
                if plan := plan_calls.get(Handler.calls):
                    content = f"```bash\nprintf plan > {plan}\n```"
                body = json.dumps(
                    {
                        "id": "test",
                        "object": "chat.completion",
                        "created": 0,
                        "model": "test",
                        "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
                        "choices": [
                            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}
                        ],
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source = root / "input"
                source.mkdir()
                (source / "input.txt").write_text("original\n")
                knowledge = root / "knowledge"
                knowledge.mkdir()
                (knowledge / "reference.txt").write_text("reference\n")
                env = dict(
                    os.environ,
                    OPENAI_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1",
                    OPENAI_API_KEY="host-only-secret",
                    MODEL_NAME="test",
                    TRACKIO_DIR=str(root / "trackio"),
                )
                result = subprocess.run(
                    [
                        sys.executable,
                        str(REPO / "scripts/run_task.py"),
                        "--input-dir",
                        str(source),
                        "--knowledge-dir",
                        str(knowledge),
                        "--runs-dir",
                        str(root / "runs"),
                        "--prompt",
                        "Smoke test",
                        "--memory",
                        "1g",
                        "--cpus",
                        "1",
                        "--command-timeout",
                        "120",
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=180,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                (run_dir,) = (root / "runs").iterdir()
                self.assertTrue(
                    (run_dir / "workspace/result.txt").exists(),
                    (run_dir / "agent.log").read_text() + str(list((run_dir / "workspace").iterdir())),
                )
                self.assertEqual((run_dir / "workspace/result.txt").read_text(), "sandbox-ok\n")
                self.assertEqual((run_dir / "workspace/input.txt").read_text(), "original\nupdated\n")
                self.assertEqual((source / "input.txt").read_text(), "original\n")
                self.assertEqual((knowledge / "reference.txt").read_text(), "reference\n")
                self.assertFalse((knowledge / "new-file").exists())
                self.assertIn("sandbox-ok", (run_dir / "agent.log").read_text())
                trace_text = (run_dir / "trace.jsonl").read_text()
                events = [json.loads(line) for line in trace_text.splitlines()]
                config_event, *events = events
                self.assertEqual(config_event["event"], "run_config")
                self.assertEqual(config_event["config"]["iterations"], iterations)
                llm_events = ["model_request", "model_response"]
                command_events = llm_events + ["command_start", "command_result"] + llm_events
                expected = []
                for i, plan in enumerate(plan_calls.values(), start=1):
                    self.assertEqual((run_dir / "workspace" / plan).read_text(), "plan")
                    expected.extend((f"planner{i}", event) for event in command_events)
                    executor_events = command_events if i == 1 else llm_events
                    expected.extend((f"executor{i}", event) for event in executor_events)
                self.assertEqual([(event["agent"], event["event"]) for event in events], expected)
                for event in events:
                    if event["event"] == "model_request":
                        role = event["agent"]
                        i = int(role.removeprefix("planner").removeprefix("executor"))
                        system_prompt = event["request"]["messages"][0]["content"]
                        self.assertIn(f"Итерация {i} из {iterations}.", system_prompt)
                        self.assertEqual("Последняя итерация." in system_prompt, i == iterations)
                requests = [event["request"] for event in events if event["event"] == "model_request"]
                self.assertEqual(requests, Handler.requests)
                self.assertEqual(requests[0]["messages"][0]["role"], "system")
                self.assertEqual(requests[0]["messages"][1]["content"], "Smoke test")
                self.assertIn("Сейчас шаг 2 из ", requests[1]["messages"][-1]["content"])
                self.assertEqual(events[1]["response"]["usage"]["total_tokens"], 110)
                self.assertEqual(events[9]["stdout"], "sandbox-ok\n")
                self.assertEqual(events[3]["exit_code"], 0)
                self.assertEqual(events[-1]["response"]["choices"][0]["message"]["content"], "DONE")
                self.assertNotIn("host-only-secret", trace_text)
                metadata = json.loads((run_dir / "run.json").read_text())
                self.assertEqual(metadata["exit_code"], 0)
                self.assertEqual(metadata["resources"]["memory"], "1g")
                self.assertEqual(metadata["resources"]["command_timeout"], 120)
                summary = json.loads((run_dir / "summary.json").read_text())
                self.assertEqual(summary["run_id"], metadata["run_id"])
                calls = 3 * iterations + 1
                self.assertEqual(summary["resources"]["llm_calls"], calls)
                self.assertEqual(summary["resources"]["total_tokens"], 110 * calls)
                self.assertEqual(summary["resources"]["iterations"], iterations)
                self.assertIsNone(summary["results"][f"iteration_{iterations}_auc"])
                self.assertEqual(summary["status"], "succeeded")
                self.assertIn("Trackio metrics logged to", result.stdout)
                check = subprocess.run(["docker", "inspect", metadata["container"]], capture_output=True)
                self.assertNotEqual(check.returncode, 0)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    unittest.main()
