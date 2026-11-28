"""Run the agent on the host and its shell commands in an isolated container."""

import argparse
from datetime import datetime, timezone
import json
import os
import math
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import uuid

REPO = Path(__file__).resolve().parents[1]


def copy_input(source, name, io_timeout=600):
    def ownership(info):
        if not (info.isfile() or info.isdir()):
            raise ValueError(f"Only regular files and directories are allowed: {info.name}")
        info.uid = info.gid = 10001
        info.uname = info.gname = "agent"
        info.mode = 0o755 if info.isdir() or info.mode & 0o100 else 0o644
        return info

    with tempfile.TemporaryFile() as archive:
        with tarfile.open(fileobj=archive, mode="w") as tar:
            for path in source.iterdir():
                tar.add(path, arcname=path.name, filter=ownership)
        archive.seek(0)
        subprocess.run(
            ["docker", "exec", "-i", name, "tar", "--no-same-owner", "-xf", "-", "-C", "/workspace"],
            stdin=archive,
            check=True,
            timeout=io_timeout,
        )


def docker(*args):
    try:
        return subprocess.run(["docker", *args], check=True, capture_output=True, text=True, timeout=120)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Docker {args[0]} failed: {exc.stderr.strip()}") from exc


def export_output(name, output, max_export_gb=20, io_timeout=600):
    with tempfile.TemporaryFile() as archive:
        subprocess.run(
            ["docker", "exec", name, "tar", "-cf", "-", "-C", "/workspace", "."],
            stdout=archive,
            check=True,
            timeout=io_timeout,
        )
        archive.seek(0)
        with tarfile.open(fileobj=archive) as tar:
            members = tar.getmembers()
            if sum(member.size for member in members) > max_export_gb * 1024**3:
                raise ValueError(f"Export exceeds {max_export_gb} GiB")
            # Never extract arbitrary device nodes or links into the host filesystem.
            if any(not (member.isfile() or member.isdir()) for member in members):
                raise ValueError("Export contains links or special files; only regular files are supported")
            tar.extractall(output, members=members, filter="data")


def container_args(
    name, image, *, knowledge_dir=REPO / "knowledge",
    memory="6g", cpus=4, pids_limit=1024, tmp_size="1g", shm_size="1g",
):
    return [
        "run",
        "-d",
        "--name",
        name,
        "--network",
        "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges=true",
        "--memory",
        memory,
        "--memory-swap",
        memory,
        "--cpus",
        str(cpus),
        "--pids-limit",
        str(pids_limit),
        "--shm-size",
        shm_size,
        "--log-driver",
        "none",
        "--tmpfs",
        f"/tmp:rw,nosuid,nodev,size={tmp_size},mode=1777",
        "--mount",
        "type=volume,destination=/workspace",
        "--mount",
        f"type=bind,source={knowledge_dir},destination=/knowledge,readonly",
        image,
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--prompt")
    task.add_argument("--prompt-file", type=Path)
    parser.add_argument(
        "--input-dir", type=Path, required=True, help="Dedicated directory of task files; all contents are copied"
    )
    parser.add_argument("--runs-dir", type=Path, default=REPO / "runs")
    parser.add_argument(
        "--knowledge-dir", type=Path, default=REPO / "knowledge",
        help="Directory mounted read-only at /knowledge (default: repository knowledge directory)",
    )
    parser.add_argument("--image", default="nano-swe-sandbox:local")
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--memory", default="6g", help="RAM limit, Docker units (default: 6g); no extra swap")
    parser.add_argument("--cpus", type=float, default=4, help="CPU quota (default: 4)")
    parser.add_argument("--pids-limit", type=int, default=1024, help="Process/thread limit (default: 1024)")
    parser.add_argument("--tmp-size", default="1g", help="RAM-backed /tmp limit (default: 1g)")
    parser.add_argument("--shm-size", default="1g", help="Shared memory limit (default: 1g)")
    parser.add_argument("--command-timeout", type=int, default=1800, help="Seconds per shell command (default: 1800)")
    parser.add_argument("--io-timeout", type=int, default=600, help="Seconds per file transfer (default: 600)")
    parser.add_argument("--max-export-gb", type=int, default=20, help="Maximum extracted output in GiB (default: 20)")
    args = parser.parse_args()
    knowledge_dir = args.knowledge_dir.resolve()
    if not knowledge_dir.is_dir():
        parser.error("--knowledge-dir должен быть существующим каталогом")
    source = args.input_dir.resolve(strict=True)
    if not source.is_dir():
        parser.error("--input-dir должен быть каталогом")
    prompt = args.prompt if args.prompt is not None else args.prompt_file.read_text(encoding="utf-8")
    if not prompt.strip() or args.max_steps < 1:
        parser.error("Нужны непустая задача и положительный --max-steps")
    if (
        not math.isfinite(args.cpus)
        or args.cpus <= 0
        or min(args.pids_limit, args.command_timeout, args.io_timeout, args.max_export_gb) < 1
    ):
        parser.error("Лимиты CPU, процессов, времени и экспорта должны быть положительными")
    for path in source.rglob("*"):
        if (
            path.is_symlink()
            or path.name in {".git", ".ssh", ".aws", ".venv"}
            or (path.name == ".env" or path.name.startswith(".env.") and path.name != ".env.example")
        ):
            parser.error(f"Уберите из входного каталога секреты/служебные файлы/ссылки: {path}")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8]
    destination = args.runs_dir.resolve() / run_id
    if destination.is_relative_to(source):
        parser.error("Каталог результатов не должен находиться внутри --input-dir")
    docker("info", "--format", "{{.ServerVersion}}")
    destination.mkdir(parents=True)
    prompt_path = destination / "prompt.txt"
    prompt_path.write_text(prompt, encoding="utf-8")
    name = f"nano-swe-{run_id.lower()}"
    metadata = {"container": name, "image": args.image, "input_dir": str(source), "status": "starting"}
    metadata["knowledge_dir"] = str(knowledge_dir)
    resources = {key: getattr(args, key) for key in ("memory", "cpus", "pids_limit", "tmp_size", "shm_size")}
    metadata["resources"] = dict(
        resources, command_timeout=args.command_timeout, io_timeout=args.io_timeout, max_export_gb=args.max_export_gb
    )
    print(f"Логи и результат: {destination}", flush=True)
    child = None
    exit_code = 1
    try:
        docker(*container_args(name, args.image, knowledge_dir=knowledge_dir, **resources))
        copy_input(source, name, args.io_timeout)
        env = dict(
            os.environ,
            NANO_SWE_CONTAINER=name,
            PYTHONUNBUFFERED="1",
            NANO_SWE_COMMAND_TIMEOUT=str(args.command_timeout),
        )
        with (destination / "agent.log").open("w", encoding="utf-8") as log:
            child = subprocess.Popen(
                [
                    sys.executable,
                    str(REPO / "src/main.py"),
                    "--prompt-file",
                    str(prompt_path),
                    "--max-steps",
                    str(args.max_steps),
                    "--trace-file",
                    str(destination / "trace.jsonl"),
                ],
                cwd=REPO,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            for line in child.stdout:
                log.write(line)
                log.flush()
                sys.stdout.write(line)
                sys.stdout.flush()
            exit_code = child.wait()
        metadata.update(status="finished", exit_code=exit_code)
    except BaseException as exc:
        metadata.update(status="error", error=str(exc))
        raise
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        try:
            output = destination / "workspace"
            output.mkdir()
            export_output(name, output, args.max_export_gb, args.io_timeout)
        except Exception as exc:
            metadata["export_error"] = str(exc)
            print(f"Не удалось сохранить workspace: {exc}", file=sys.stderr)
            exit_code = 1
        finally:
            try:
                docker("rm", "-f", "-v", name)
            except Exception as exc:
                metadata["cleanup_error"] = str(exc)
                print(f"Проверьте удаление контейнера {name}: {exc}", file=sys.stderr)
                exit_code = 1
            metadata["launcher_exit_code"] = exit_code
            (destination / "run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
