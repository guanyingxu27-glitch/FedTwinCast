# Reproducing paired delivery outcomes

This directory evaluates four decoders on each wireless training trajectory. Original, Single, FedTwinCast and Local projection share the same target and received packets within each round. The client updates its persistent cache with the original gains. The comparison covers two model configurations, three tasks, six training seeds and 15 link histories. Each of the 540 runs contains 360 rounds and 24 clients. The protected path is active from round 14. Test queries recur across rounds and trajectories.

## Check the supplied inputs

Run from the repository root. Python 3.11 and NumPy suffice for these three checks. Use `sha256sum` on Linux and keep Python assertions enabled throughout the workflow.

```bash
sha256sum -c SHA256SUMS.txt
python -B paired360/code/recount.py --inputs
python -B paired360/test_recount.py
```

An input check verifies the protocol, file digests, action layout and coverage. It explicitly reports `predictions_checked: false`. The small unit tests use temporary fixtures, including an adverse outcome. Neither step trains a model.

* `sealed/` contains the selected on-wire actions, validation indices and digests for replay. The short study has a separate archive of wire controls. These files fix the decisions being evaluated. To examine how the server **chose** the actions, run the fresh-selection procedure below.
* `reference/manifest.json` binds the archived controls to their historical rate locks and source fingerprints. The installer records the currently staged runtime separately. The archive predates the portable source layout and failure diagnostics.
* `reference/record_digests.csv` stores one row of digests per run. The input check binds the action source and label order. Prediction, client-assignment and error checks require actual replay files. Digests allow comparison with the archive, but cannot reconstruct predictions or independently establish the date of a run.
* `evidence/ledger/` contains aggregate accounting inputs for the short study. It includes measurements from the historical platform. See [data attribution](../ATTRIBUTION.md) for data access. Download the model and dataset assets separately. The repository excludes individual predictions, per-query labels, training tensors and private run logs.

## Reproduce the long study

Use the Linux, Bash, CUDA and Python environment in the [training instructions](../README.md). Install pandas and matplotlib for analysis. Choose a new absolute work directory outside this checkout, with no spaces or non-ASCII characters. Use a new workspace when changing code or selection mode.

```bash
set -euo pipefail
R="$PWD"
export W="$HOME/ftc-paired"
for m in q15 q30; do
  for task in banking clinc massive; do
    bash tools/prepare.sh "$W" "$m" "$task" {62001..62006}
  done
done
```

Choose **one** of the two installation paths.

### A. Replay the archived decisions

```bash
python -B paired360/code/install.py "$W"
```

This reruns training and reconstructs packets using the recorded decisions. The replay compares generated targets, packet digests, parameter errors and checkpoint predictions with recorded fingerprints. The original run used the conventional head. This path does not rerun the gain search.

### B. Repeat selection and wireless decision search

Run the following from the checkout after preparing a separate workspace. The original protocol locks rates on validation data. The transfer script then produces the wireless runs. The installer derives a new action archive from those local receipts. This option applies only to the 360-round study.

```bash
for m in q15 q30; do
  for task in banking clinc massive; do
    bash tools/run.sh "$W" "$m" "$task" original select
    bash tools/run.sh "$W" "$m" "$task" original lock
    bash tools/run.sh "$W" "$m" "$task" original confirm
    for seed in {62001..62006}; do
      bash tools/run.sh "$W" "$m" "$task" original-radio "$seed" {0..14}
    done
  done
done
python -B paired360/code/install.py "$W" --fresh
```

### Run the queue and count actual outcomes

```bash
cd "$W"
source conv360/scripts/env.sh
set_model_size q15
export TMC_TASK=banking
python -B paired360/code/paired.py 62001 0 --probe 15
for m in q15 q30; do
  set_model_size "$m"
  python -B paired360/code/jobs.py 1
  python -B paired360/code/sample_clock.py
done
python -B paired360/code/recount.py --results paired360/results
python -B paired360/code/recount.py --results paired360/results --compare-archive
```

The probe does not write a completed trial. The queue includes the probe case. A job is skipped only when the corresponding array and receipt pass validation. Preserve incomplete pairs for diagnosis. Keep model outputs in separate roots if splitting the job across machines. Pass both result roots after `--results` and retain their sibling bindings and action files.

`recount.py` reads each result array and its receipt. It computes increases and decreases relative to the original gains for rounds 14–360. It counts a correction when Single is wrong and FedTwinCast is correct, and a new error for the reverse transition, over all rounds. `shared_gain / single_gain` measures overlap of improvements. The script counts repeated query evaluations, not independent test examples. The parameter bound does not imply a bound on classification errors.

Missing, duplicate, mismatched or incomplete runs prevent a complete summary (exit 2). The optional comparison reports digest differences (exit 1) while retaining newly measured outcomes for a complete run. A fresh selection has its own source receipt, so that field is checked against its local binding and excluded from the historical comparison. Different hardware or numerical libraries can change a fingerprint. Preserve the first divergent run and its environment. Do not relabel fresh runs as recovered originals.

## Short study, timing and derived tables

This additional workflow requires the licensed cellular archive in `CELL`. Run after the long study. The name `table4` is a historical file prefix for the 24-broadcast study. A terminal snapshot and statistics over multiple broadcasts answer different questions.

```bash
cd "$R"
python tools/prepare_delivery.py "$W" "$CELL"
cd "$W"
source conv360/scripts/env.sh
set_model_size q15
for task in banking clinc massive; do
  export TMC_TASK="$task"
  python -B paired360/code/table4.py {62001..62006}
done
python -B paired360/code/capacity.py 12 24 25 26 27 32 48 96
```

Run the timing suite separately on an idle Linux host with the same CPU affinity throughout and NVIDIA management tools available. Timing measurements are machine dependent.

```bash
set_model_size q15
export TMC_TASK=massive
for proc in cpu_cost isolated; do
  for size in q15 q30; do
    for task in banking clinc massive; do
      python -B "paired360/code/$proc.py" "${size}_${task}" 24
    done
    for n in 12 26 48 96; do
      python -B "paired360/code/$proc.py" "${size}_massive" "$n"
    done
  done
done
python -B paired360/code/switch.py
for job in budget short_results short_budget endpoint_check reduce pool contrast wire micro recovery severity outages receipts reception_loss; do
  python -B "paired360/code/$job.py"
done
python -B paired360/code/clock_eval.py --sweep
python -B paired360/code/check_public.py
python -B paired360/code/audit_predictions.py
```

`check_public.py` checks the generated tables under `paired360/tables`. `audit_predictions.py` separately groups the per-query tensors by client. Retain the receipts, arrays, logs and protocol with the tables. Public inputs alone do not establish that someone ran these experiments.

## Packing failures

The study prototype stops when packing verification fails. The separate
post-study reference function `verified_send.prepare` implements the protocol
fallback for a server with an already verified baseline. It returns the
entire original packet sequence on a candidate packing failure. An invalid
baseline or invalid group selection raises an error. The caller must log
the returned fallback flag and reason. This function is separate from the
historical training and evaluation paths. To exercise it in a prepared
workspace, run the following commands.

```bash
cd "$W"
source conv360/scripts/env.sh
set_model_size q15
export TMC_TASK=banking
python -B paired360/code/test_verified_send.py
```
