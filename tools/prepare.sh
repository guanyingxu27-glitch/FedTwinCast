#!/usr/bin/env bash
# Usage: bash tools/prepare.sh /abs/work q15 massive 62001 62002
set -euo pipefail
if (( $# < 4 )); then echo 'WORK SIZE TASK SEED [SEED ...]' >&2; exit 2; fi
dir="$(cd "$(dirname "$0")" && pwd)"
work=$1
size=$2
task=$3
shift 3
python "$dir/stage.py" "$work" --assets --size "$size" --task "$task"
cd "$work"
source conv360/scripts/env.sh
export TMC_TASK="$task"
if [[ ! -f conv360/aux/libinterval.so ]]; then bash conv360/scripts/build_iv.sh; fi
# Data splits use the common Qwen2.5 tokenizer.
export PYTHONPATH="$PWD/src"
if [[ "$task" == massive ]]; then python src/prepare_massive.py; fi
if [[ ! -s tasks/"$task"/intent.json ]]; then python src/train_task.py "$task" data; fi
if [[ "$size" == q30 ]]; then
  for n in intent.npz intent.json;do
    if [[ ! -f "repl24/large/$task/$n" ]]; then cp "tasks/$task/$n" "repl24/large/$task/$n";fi
    cmp "tasks/$task/$n" "repl24/large/$task/$n"
  done
  export PYTHONPATH="$PWD/repl24/large_code:$PWD/src"
  code=repl24/large_code
  root="repl24/large/$task"
  cache="cache/r190-tmc-3b/$task"
else
  code=src
  root="tasks/$task"
  cache="$root"
fi
if [[ ! -s "$cache"/intent_pre.npy || ! -s "$root"/intent_pre.json ]]; then python "$code"/train_task.py "$task" cache; fi
if [[ ! -s "$root"/last_check.json ]]; then python "$code"/train_task.py "$task" check; fi
python "$code"/train_task.py "$task" train "$@"
set_model_size "$size"
python conv360/scripts/mview.py dev "$@"
