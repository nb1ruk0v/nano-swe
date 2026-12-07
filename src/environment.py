import os
import re
import subprocess


def run(command: str):
    container_name = os.getenv("NANO_SWE_CONTAINER")
    if not container_name:
        raise RuntimeError("Контейнер не задан. Запустите агента через scripts/run_task.py")
    timeout = int(os.getenv("NANO_SWE_COMMAND_TIMEOUT", "1800"))
    if timeout < 1:
        raise ValueError("NANO_SWE_COMMAND_TIMEOUT должен быть положительным")
    m = re.search(r"```(?:bash)?\s*\n(.*?)```", command, re.DOTALL)
    if m:
        cmd = m.group(1).strip()
    else:
        cmd = command.strip()
    return subprocess.run(
        [
            "docker",
            "exec",
            "--workdir",
            "/workspace",
            container_name,
            "timeout",
            "--signal=TERM",
            "--kill-after=5s",
            f"{timeout}s",
            "bash",
            "-o",
            "pipefail",
            "-lc",
            cmd,
        ],
        capture_output=True,
        text=True,
        timeout=timeout + 15,
    )
