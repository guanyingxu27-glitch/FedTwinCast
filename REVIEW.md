# FedTwinCast • Reproducing the additional checks

This directory adds a matched study of delivery, training and system cost to
the [original reproduction instructions](README.md). The two settings differ.
The 24-version study holds the target sequence fixed and replays imperfect
wireless reception. The controlled training comparison changes how updates
are formed and transported, and runs for 360 rounds over a reliable downlink.
In the 360-round wireless study, each link history has its own training
trajectory. Within each run, training reads the persistent baseline cache.
The two update paths (original and protected) produce identical target
digests at all 360 rounds, and the five decoding rules share this target.
For a given model, task, optimizer setup and seed, the 15 radio histories
share the initial target and already show differences at round two.
The supplementary analysis reads those stored results without retraining.
See wire_trajectories.csv and wire_groups.csv.

### Historical values and new measurements

For the full-round comparison with Single and Local projection, use
[paired360](paired360/README.md). The conventional-head transfer, the
multiview training comparison and the classifier ablation use different
protocols. Reusing the same test split with fresh training seeds measures
sensitivity to training randomness.

Earlier report templates included fixed numbers and assertions about
observed outcomes. The updated review pages derive the reported values
from their input tables. For a separate regression check on an existing
review directory, run the following from this checkout.

```bash
python tools/check_archived_metrics.py "$T"
python tools/check_archived_metrics.py "$T" --only opportunity_total
```

The targets in `tools/archived_metrics.json` record historical counts
and rounded percentages. Only the optional comparison tool reads them.
Differences and missing tables yield a nonzero exit code. Use the
per-run checks below to investigate them. Matching a published number
does not authenticate its underlying data. A legacy receipt records the
source that generated it. Keep matching historical code and receipts
together and stage the updated code in a separate, empty directory.

## 1. Check the results without a GPU

Point `T` at the `conv360/tables/review` directory in the results archive.
The checks run on a CPU with Python 3.11 or later, NumPy and pandas.
To install the analysis and plotting dependencies, run
`python -m pip install numpy pandas matplotlib pymupdf`. The local analysis
environment uses Python 3.13.7, NumPy 2.2.6, pandas 3.1.0, Matplotlib 3.11.2
and PyMuPDF 1.28.2. GPU training uses the separate environment described
in the original README. Leave assertions enabled.

```bash
T="/absolute/path/to/extracted-results/conv360/tables/review"
OUT="$HOME/ftc-redraw"
sha256sum -c SHA256SUMS.txt
python tools/check_review.py "$T"
```

This checks the candidate and mask denominators, recomputes the terminal
outcomes from paired counts, sorts the 24 accuracies before computing the
worst decile, reconciles both communication denominators, finds each
validation winner, and checks the equal-byte and feedback-off comparisons.
The script reconstructs the paired accuracy contrasts on both channels
from the per-receiver counts, explicitly iterates over the 46,656 ordered
six-seed resamples and recomputes the leave-one-link and leave-one-task
ranges. It checks the observed grid boundaries on 270 recorded directions.
These are arithmetic checks on the release data, not a second model run.
The folder should include both `*_class_counts.npz` files. The three arrays
in each give true, predicted and correct counts by class, padded with zeros
to 150 classes. Rows align with `client_macro_f1.csv` plus `shared_devices.csv`
or with `final_score_rows.csv`, respectively. For each row divide twice
the number of correct predictions by the sum of true and predicted counts
per class, then average over classes with positive true counts. A score
of 100 is perfect. The 2,844 endpoint rows include the same observation
under multiple comparisons. Do not add them as if they were independent.
These counts do not include individual test labels or requests.
The verifier cannot regenerate a model prediction from a summary. For a computational
replication, use the steps below.

For the plots, install Matplotlib. The output path must not yet exist.
The optional flag `--pdf-only` skips the SVGs and 600 dpi PNGs.
Install Times New Roman for the original typesetting, or explicitly request
`--alternative-font` for Liberation Serif. The optional `--report` flag
requires PyMuPDF, XeLaTeX with xeCJK and the Times New Roman, SimSun and
SimHei fonts. The supplied CSVs remain unchanged.

```bash
python tools/replot.py "$T" "$OUT"
```

For R45 and R46, `python conv360/review_joint.py "$WORKING_COPY"` can
regenerate both joint tables from the step-locked score files. Point
`WORKING_COPY` at a separate writable copy of the review tables so the
original evidence stays unchanged. The offline verifier independently
checks the joint counts and reconstructs all 288 pointwise intervals from
46,656 ordered resamples. The three-metric comparisons are exploratory.

The 46 review charts and the terminal row for the paper appear in
`$OUT/outputs/ReviewCharts`. The corresponding scripts are grouped by
topic under `conv360/review_fig*.py`. Their inputs are the CSVs named by
`read()`. The article's original tables and the plots of training losses
and stability use the original protocol described in the README.
Training does not require the plotting or document-rendering scripts.

Each chart also writes an entry in `outputs/ReviewSources`. These records list
the CSVs read to draw that figure and the plotting modules on the export stack.
SHA-256 binds the files to the actual run. The supplementary source table is
separate from the main paper's plot index. The new panel for Fig. 8 uses the
same terminal records as the supplementary figures.

## 2. One fresh training study

The original README lists the pinned dependencies, hardware, checksums and
preparation steps. Use a new Linux workspace outside the source tree with
file names limited to ASCII letters, digits, slashes, dots, underscores and
hyphens. Allow space for four-byte intermediate arrays and cached activations.
Only the initial input download requires network access. For offline runs,
stage the pinned files as described in the [README](README.md).

Run the commands below from the repository root. Repeat with
`M=q15` and `M=q30` and each of `banking clinc massive`. The identifiers
refer to Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct. The first list covers the six original paired
training seeds. The separate
confirmation study uses six different seeds. Keep both distinct from the
previously locked repetition of the equal-byte study.

```bash
W="$HOME/ftc-work"
M=q30
T1=banking
seeds=(62001 62002 62003 62004 62005 62006)
bash tools/prepare.sh "$W" "$M" "$T1" "${seeds[@]}"
review () { bash tools/review.sh "$W" "$M" "$T1" "$@"; }
review check

bash tools/run.sh "$W" "$M" "$T1" val
bash tools/run.sh "$W" "$M" "$T1" close

review dev --steps 7
review seal --steps 3
review seal --steps 7

bash tools/run.sh "$W" "$M" "$T1" held-features "${seeds[@]}"
for k in 3 7; do
  review held --steps "$k"
  review report --steps "$k"
done
```

The development pass reuses the original multi-view validation files for
the first eight methods only after checking their digests, source versions,
seed, task configuration and rate. Prior locks are immutable. The three-rate
study is the first three entries of the seven-rate study. The chosen rate
maximizes the number of correct validation predictions across all six seeds
and rounds 336, 342, 348, 354 and 360. Ties use the first entry. The choice
of external comparator follows the same rule over six external methods.
The alternative comparison with the largest test mean is descriptive and
does not choose a learning rate. The training loop never updates a model
using held-out examples. Each evaluation pass also verifies that its server
digests, participant sequence, byte counts and last five development
predictions match the selected development pass.

A small development-only smoke run may use
`review dev --steps 3 --seeds 62001 --heads single --methods ffa` after
preparation. It cannot seal a partial grid. Output summaries appear in
`$W/conv360/analysis/clean_choices/$M/$T1`. Array archives are under
`$W/cache/ftc-review-r1`. The working directory is intentionally separate
from the authors' original archive layout. The historical
`review_equal_seal.py` and `review_wide_seal.py` in the source tree
describe how existing runs from the original archive were matched and
deduplicated. The clean runner does not require that archive.

### Independent confirmation of the same-head comparison

After sealing the seven-rate validation search, run the following commands
for each model and task. Keep all task files in the same workspace. The new
seeds are 62301 to 62306. They vary initialization, client participation
and within-client minibatches under the same request split. The external
competitor for the primary comparison was selected on the original six
validation seeds. There is no further parameter search or stopping rule.

```bash
review repeat init
review repeat run
review repeat report
```

After all six model and dataset combinations finish, run the following command.

```bash
review repeat effects
```

The 720 training runs cross two backbones, three tasks, two readouts,
ten training procedures and six held-out training seeds for 360 rounds.
Compare the mean gap to the validation-selected external procedure between
readouts, first averaging the six task/model cells within each seed.
The final command prints the six paired differences, their mean, and the
two-sided sign-test probability (dropping exact ties). This contrast
includes the selected step and comparator under each readout. The old
test requests are reused. This is conditional on this split; it is not a
new dataset or an independent test-set evaluation.

The supplementary tables seed_peers.csv and seed_counts.csv also show
post-hoc comparisons to the highest score among the six external methods
on *each* training seed. These comparisons use integer counts for accuracy.
They are distinct from the highest six-seed mean and from the primary,
validation-selected reference. The stronger reference including Full B
always excludes the method being assessed. Do not treat 36 pairs that
share six seeds as 36 independent replications.

## 3. Matched controls and time costs

After preparing test features, run the following commands. Execute serial
timing on an otherwise idle GPU, as a separate job. Each step is explicit.
On a shared server the host scheduler can still affect absolute time.

```bash
review serial
review cross
review noack
```

- `serial` repeats the original multi-view choices. Each method has 360
  rounds and records synchronized round time, cumulative elapsed time at
  66 checkpoints, and peak PyTorch allocation. Cached frozen layers and
  data transfer across a real network are outside the stopwatch.
- `cross` covers the fixed nominal rates, original choices and early-rate
  controls. The selected multi-view cases are already covered by the serial
  runs. Rates come from the original development decisions in
  `review/choices` and the immutable method rules. `single` and `multi`
  distinguish the readout. `right`, `fedtwincast`, `low` and `shaped`
  denote Full B, FedTwinCast, FTC-R4 and FTC-R4+. The fixed-rate comparisons
  use 0.004 for these four entries. Supporting the standard readout in the
  last two configurations requires encoding all-zero 64-entry blocks. For
  a zero quantizer unit we require all entries to be zero or strictly below
  the fp16 round-to-zero boundary in magnitude. Every odd integer code
  satisfies |q| ≤ q². The final least-squares scale is therefore bounded in
  magnitude by the largest input entry and rounds to zero. A zero-scale
  group still pays the same bytes. The event arrays record these cases.
- `noack` fixes the readout and optimizer within each of the three compressed
  downlink variants. A separately generated original-gain stream never
  consumes client feedback. Its 24 persistent states must match the protected
  stream exactly in every shared round. The work copy is scored separately
  on the same held-out requests. Under a second comparison the original-gain
  stream may train longer using the unspent feedback bytes. The continued
  rounds use the learning-rate floor, the same sampler, and no re-selection.
  This control isolates an inference intervention at equal rounds and a
  different use of a fixed budget in the longer run.

Use the main README to reproduce the training comparisons against independent
external methods at 32, 16 and 4 bits. Those are communication-budget
comparisons. They do not constrain all methods to the same elapsed time.
The 360-round matched grid is a different comparison.

## 4. Fixed-target wireless study

Prepare both records as in the README. For the cellular input acquire
the original archive described in [ATTRIBUTION.md](ATTRIBUTION.md).
It is not included. Run `prepare_delivery.py` once per new work tree.
It checks the 15 gNB histories and 18 cellular histories. The archived
gNB mask array and numerical identifiers are retained for the independent
reference and the population-size tests.

```bash
python tools/prepare_delivery.py "$W" "$CELL"
review test-exact
review window-data "$CELL"
review feedback
review sockets
```

The exact arithmetic program needs a C++17 compiler and GMP headers
(or the specified gmpy2 wheel). `test-exact` compiles it and compares
nine fixtures with Python rational arithmetic. `feedback` includes the
independent dynamic program and the loss sweep. `sockets` measures local
protocol processing and process-to-process delivery on one host.

For each prepared model and task, with the matching shell variables from
section 2, run the following. Do not run different jobs that write the
same output concurrently.

```bash
review main-data
review cell-data
review exact
review bound
review 5g_projection
review shared
review margin
review window
review cycles
if [ "$T1" = massive ]; then review scale; fi
```

The `window-data` stage must run once per worktree. It reads the same
full public archive as `prepare_delivery.py`. Use an absolute path for
`CELL`. It reconstructs the 20, 25, 30, 40 and 50 ms deadlines and checks
the three primary schedules and priors. The `window` step in each model
and task replays the 23 previous persistent states and evaluates all six
final-version decoding rules. The original-gain branch is the only writer.
This is a paired sensitivity analysis of the whole delivery protocol,
including its prior, not an estimate of an isolated radio parameter.

The extraction step exports datagrams and fixed candidate proposals.
The exact program reconstructs the persistent path from the transmitted
bytes, scores all 1,024 packet subsets with exact integer arithmetic on the
stored binary64 operands, and then compares against the recorded decisions.
Repeated inputs may share a computed result. The reported number of mask
cases is a logical count. The arithmetic claim is conditional on the stored
operands. It does not convert a parameter loss into a task loss.

The task replay keeps the target, deadlines, client IDs and test examples
paired. It also measures common and skewed test panels. Classification
outputs are not a deployment trace. The unit of an adverse event is a
client-delivery comparison with the original gain on the same test rows.
A lower-decile mean for 24 clients averages the lowest two values plus
40 percent of the third, divided by 2.4. Repeated deliveries are not i.i.d.
users. Do not treat the 1,024 trial masks as equiprobable radio outcomes.

For the paired execution-cost check, run `review overlap` on the available
CPUs. The reference run was collected while other workers were active.
Once GPU workers have exited, rerun the paired scheduler in reverse order
with `review isolated` and run `review receiver`. The latter uses one pinned
logical CPU and the received datagrams of one client at a time. It includes
packet parsing and reconstruction. Neither the inverse model transform
nor the application inference, radio hardware or power draw is timed.

## 5. Standalone replication record

The Linux smoke test used independently staged source code and the existing
prepared BANKING77 model inputs on a 3B server. It regenerated the development
and test readout features for seed 62001 and reran 360 training rounds for each
of two locked settings, separately for validation and evaluation. All 28
comparison fields for single-head FFA-LoRA and all 35 for multi-view FTC-R4
matched the original evaluation arrays exactly, including predictions, target
digests, participant order, learning rates and protocol costs. Mode labels,
timestamps and stopwatch fields were excluded. These checks use the same
inputs and seed as the original study. They are code verification, not new
statistical replications. See **review/replay.json**. The final offline
plotting and validation-cache reuse helpers are separate from the two tested
model loops.

## 6. Provenance and limitations

The project code is available under the [MIT License](LICENSE).
The [attribution file](ATTRIBUTION.md) covers external data separately.
The verification directory contains no credentials, pretrained weights,
test text or raw user logs. Historical analysis scripts in `conv360/`
may expect the authors' complete raw archives. The offline check and
replot commands in section 1 read the released CSVs and both class-count
NPZ files from the same directory. Independent
reruns from public inputs use the Linux entry points above. Exact bit
patterns can depend on the CPU, BLAS, GPU and library versions. Preserve
failures, numerical guards and unmatched rows when adapting to a new build.
