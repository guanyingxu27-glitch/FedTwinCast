#!/usr/bin/env bash
# Explicit local entry points. No scheduler, telemetry, downloads or silent copy of a test result.
set -euo pipefail
if (( $# < 4 ));then echo "usage: WORK q15|q30 massive|banking|clinc STAGE [args]" >&2; exit 2;fi
cd "$1";test -f .fedtwincast
source conv360/scripts/env.sh
set_model_size "$2"
export TMC_TASK="$3"
case "$TMC_TASK" in massive|banking|clinc) ;; *) exit 2;; esac
stage=$4;shift 4
if [[ -n "${PYTHONOPTIMIZE:-}" ]]; then echo 'Do not disable assertions.' >&2; exit 2; fi
S=conv360/scripts
export FRACTION="${FRACTION:-0.55}"
all=(62001 62002 62003 62004 62005 62006)
case "$stage" in
 check)
  python -B "$S"/review_smoke.py ;;
 dev|held|seal|report)
  python -B "$S"/review_sweep.py "$stage" "$@" ;;
 repeat)
  python -B "$S"/review_second.py "$@" ;;
 serial)
  python -B "$S"/review_cross.py serial "$@" ;;
 cross)
  python -B "$S"/review_subnormal.py cross "$@" ;;
 noack)
  python -B "$S"/review_noack.py "$@" ;;
 feedback)
  for s in synthetic deadlines size12 size24 size48 size96;do python -B "$S"/review_sync.py "$s";done ;;
 sockets)
  for s in iid gnb;do python -B "$S"/review_fast.py "$s";done
  for n in 12 24 48 96;do
   python -B "$S"/review_loop.py "$n"
   python -B "$S"/review_loop_pair.py "$n"
  done ;;
 main-data)
  python -B -m broadcast "${all[@]}"
  python -B -m panels "${CPU_WORKERS:-2}" "${all[@]}"
  python -B "$S"/review_extract.py
  python -B -m inference main ;;
 cell-data)
  python -B -m delivery "${all[@]}"
  # These 30 ms records control the primary paired task evaluation.
  for sd in "${all[@]}";do for j in 1 4 7 10 13 16;do
    python -B -m cellular one "$sd" "$j"
  done;done
  python -B -m inference cell
  python -B "$S"/review_taskdata.py ;;
 test-exact)
  bash "$S"/review_build.sh
  python -B "$S"/review_exact.py test ;;
 exact)
  test -e conv360/aux/exact_review.so
  for sd in "${all[@]}";do python -B "$S"/review_exact.py "${CSIZE}_${TMC_TASK}_$sd";done ;;
 scale)
  [[ "$TMC_TASK" == "massive" ]]
  for n in 12 24 48 96;do for kind in base tile;do python -B "$S"/review_scale.py "$n" "$kind";done;done ;;
 5g_projection)
  if [[ "$CSIZE" == "q15" ]];then python -B -m fixed_projection "${all[@]}";else python -B "$S"/review_5g_projection.py;fi ;;
 window-data)
  python -B "$S"/review_window_data.py "$1" ;;
 window|bound|shared|margin|cycles|isolated|overlap|receiver)
  python -B "$S"/"review_$stage.py" "$@" ;;
 *)
  echo "No such review stage: $stage" >&2; exit 2;;
esac
