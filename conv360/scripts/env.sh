set -euo pipefail
umask 077
cd /root/tmc190
export PATH="$PWD/py311/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export R190_BASE="$PWD" LDIR="$PWD/conv360"
mkdir -p "$LDIR/logs" "$LDIR/runs" "$LDIR/aux" "$LDIR/archives" "$LDIR/analysis" "$LDIR/locks"
export PYTHONPATH="$LDIR/scripts:$PWD/repl24/serializer2:$PWD/repl24/scripts:$PWD/src"
set_model_size () {
 export CSIZE="$1"
 local general="$PWD/repl24/scripts:$PWD/src"
 case "$1" in
 q15) export PYTHONPATH="$LDIR/scripts:$PWD/repl24/serializer2:$general";;
 q30) export PYTHONPATH="$LDIR/scripts:$PWD/repl24/flex3:$PWD/repl24/serializer2:$PWD/repl24/large_code:$PWD/src:$PWD/repl24/scripts";;
 *) return 13;;
 esac
}
