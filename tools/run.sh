#!/usr/bin/env bash
# Every invocation is explicit. There is no job submission, rental or shutdown.
set -euo pipefail
if (( $# < 4 ));then echo 'WORK SIZE TASK ACTION [arguments]' >&2; exit 2;fi
cd "$1"
test -e .fedtwincast
source conv360/scripts/env.sh
set_model_size "$2"
export TMC_TASK="$3"
case "$TMC_TASK" in clinc|massive|banking) ;; *) exit 4;; esac
mode="$4"
shift 4
case "$mode" in
  check|val|close|held) python conv360/scripts/viewtrain.py "$mode" "$@";;
  held-features) python conv360/scripts/mview.py held "$@";;
  original) python conv360/scripts/original.py "$@";;
  coded-control) python conv360/scripts/sbwire.py "$@";;
  coded-sweep) python conv360/scripts/sbcases.py "$CSIZE" "$@";;
  check-code) python conv360/scripts/sbframe.py;;
  fixed-target) python conv360/scripts/endpoint.py confirm 360 "$@";;
  bands) python conv360/scripts/detail.py "$@";;
  band-code) python conv360/scripts/bands.py;;
  low-radio) python conv360/scripts/lowradio.py "$@";;
  round-check) python conv360/scripts/sbround.py;;
  low-rank) python conv360/scripts/compressed.py "$@";;
  factorial) python conv360/scripts/factorial.py "$@";;
  fresh-prepare) python -B conv360/scripts/fresh.py prepare "$@";;
  fresh-train)   python -B conv360/scripts/fresh_fit.py "$@";;
  skew) python conv360/scripts/skew.py "$@";;
  carry) python -B conv360/scripts/carry.py "$@";;
  check-r4) python -B conv360/scripts/check_r4.py "$@";;
  guard) python -B conv360/scripts/guard_train.py "$@";;
  orientation) python -B conv360/scripts/orientation.py "$@";;
  narrow) python -B conv360/scripts/lowcap.py "$@";;
  transport) python conv360/scripts/transport.py "$@";;
  binary-frame) python conv360/scripts/binary_frame.py "$@";;
  shaped-radio) python conv360/scripts/shaperadio.py "$@";;
  tuned-frame) python conv360/scripts/tuned_frame.py "$@";;
  single-frame) python conv360/scripts/single_frame.py "$@";;
  half-sb) python conv360/scripts/half_sb.py "$@";;
  expand) python conv360/scripts/extend_lr.py "$@";;
  packet-shape)
    case "${TMC_ARM:-}" in identity|shaped) ;; *) echo 'Set TMC_ARM to identity or shaped.' >&2;exit 5;; esac
    python conv360/scripts/packetshape.py "$@";;
  cap) python conv360/scripts/totalcap.py "$@";;
  screen-shape) python conv360/scripts/shapeopt.py "$@";;
  verify-ties) python conv360/scripts/scoreties.py "$@";;
  screen-loss) python conv360/scripts/trainloss.py "$@";;
  screen-width) python conv360/scripts/width.py "$@";;
  screen-frame) python conv360/scripts/rankscan.py "$@";;
  screen-basis) python conv360/scripts/upscan.py "$@";;
  original-radio) python conv360/scripts/transfer.py "$@";;
  radio) python conv360/scripts/viewradio.py "$@";;
  pilot) python conv360/scripts/viewpilot.py "$@";;
  probe) python conv360/scripts/devprobe.py;;
  *) echo 'Unknown stage' >&2;exit 3;;
esac
