import re
import subprocess


def run(command: str):
    m = re.search(r"```(?:bash)?\s*\n(.*?)```", command, re.DOTALL)
    if m:
        cmd = m.group(1).strip()
    else:
        cmd = command.strip()
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60)
