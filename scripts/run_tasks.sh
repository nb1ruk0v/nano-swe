#!/usr/bin/env bash
set -eu

cd "$(dirname "$0")/.."

if [ "$#" -eq 0 ]; then
  set -- task-001 task-002
fi

for task in "$@"; do
  case "$task" in
    task-001|task-002) ;;
    *) echo "Unknown task: $task" >&2; exit 2 ;;
  esac
  echo "Running $task"
  .venv/bin/python scripts/run_task.py --holdout-dir "runs/$task/holdout-v1"
done
