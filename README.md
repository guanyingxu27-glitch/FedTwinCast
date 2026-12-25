# FedTwinCast

**FedTwinCast** is a framework for broadcasting low-rank adaptation (LoRA)
updates in federated learning. Two clients can receive the same packets
yet reconstruct different adapters because earlier packet losses have
left them with different cached states. A shared change to the decoding
gains can therefore reduce one client's reconstruction error and increase
another's.

## Architecture

[![FedTwinCast architecture showing client caches, feedback coding at the edge, and paired decoding in receiver digital twins at the server](docs/fedtwincast-architecture.png)](docs/fedtwincast-architecture.pdf)

[View the vector PDF](docs/fedtwincast-architecture.pdf)

1. **Synchronize on demand.** The edge node records which packets reached
   each client on time. It indexes the reception histories consistent with
   the group acknowledgments and can send part of the index in advance.
   After a switch request, the next acknowledgment carries the remaining
   index bytes and the new reception bitmaps.
2. **Test a shared gain before broadcast.** The server replays past
   transmissions using the recovered histories to reconstruct each
   receiver's decoding state. It fits candidate gains for each group.
   Each digital twin compares the candidate and baseline from the same
   prediction under the same trial reception mask. If any feasible mask
   increases any group member's error, the server rejects the change.
   It selects among passing groups subject to packet capacity.
3. **Keep the cache independent of the correction.** After broadcast,
   each client decodes the packets it actually received. The baseline
   decoder updates the persistent cache. A selected correction applies
   only to a temporary copy used for inference.

The joint test protects each client's **block-weighted squared parameter
reconstruction error** relative to baseline decoding on the same reception
trace. Classification accuracy is evaluated separately.

This guide covers training and wireless replay. See [REVIEW.md](REVIEW.md)
for supplementary experiments, numerical checks and plots.

For the **360-round paired wireless evaluation**, follow the
[replay and independent counting guide](paired360/README.md). It includes
two distinct workflows for replaying frozen actions and regenerating them.
The input audit alone does not verify any prediction or performance claim.

**Rate selection.** The primary multiview comparison selects rates on
validation data for the six external methods, Full B and FedTwinCast.
FTC-R4 inherits the FedTwinCast choice for the same model and task.
FTC-R4+ uses a separate two-rate comparison (0.004 and 0.012).
The common seven-rate sweep belongs to the classifier ablation.
See [the evaluation protocol](REVIEW.md) for the separate study designs.

## What the comparison measures

- The **decoder** claim concerns a block-weighted squared error of the
  transmitted parameter on a fixed target, cache, and packet mask. The
  counterfactual uses the original gains on that same mask. The client
  never writes the protected inference copy into its persistent cache.
- **Reliable training** evaluates optimization and compression when all
  ten packets arrive. It cannot demonstrate a protection effect under loss.
  **Wireless replay** uses measured packet traces and independent real
  receiver updates. Neither experiment represents training on phones.
- The **shared readout** is an additional predictor evaluated for every
  method. Compare methods *within* each protocol. An improvement over
  the conventional readout is not evidence that the gain test improved
  classification. The held-out cohorts are unchanged from the earlier
  study. They are not a second independent population.
- The six named algorithms, factor averaging and full right-factor
  transmission are research implementations under one protocol. These
  numbers do not reproduce benchmarks from the respective original papers.

## Environment and inputs

Reference environment: Linux x86-64 (Ubuntu 20.04.5), GCC 9.4.0, Python
3.11.18, PyTorch 2.7.1 with CUDA 12.8, RTX PRO 6000 Blackwell (96 GB).
A headless CUDA installation and an executable local work volume are
required. Runtime depends on the active worker count. Run each command
from the checkout in a Python 3.11 environment with assertions enabled.
Use a new, absolute output path with no spaces, outside the checkout.
Allow at least 60 GB of disk space for both models, activations and logs.

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
sha256sum -c SHA256SUMS.txt
export W="$HOME/ftc-run"
bash tools/prepare.sh "$W" q15 banking 62001
bash tools/run.sh "$W" q15 banking check --seeds 62001 --methods right fedtwincast
python tools/verify.py check "$W/conv360/analysis" --models q15 --tasks banking
```

`prepare.sh` downloads only the inputs for the requested pair. Hashes in
[sources.json](sources.json) are mandatory. To work offline, start with
`python tools/stage.py "$W"`, then place the files at the corresponding
paths under `$W` before running the preparation command. The script
builds the outward-rounded interval routine, generates the split,
checks the final-block implementation against the backbone, caches the
outputs of the frozen layers, warms up the initial adapter, and creates
calibration and validation features. The earlier 24-round routine in
the initializer constructs the original adapter trajectory. The
long-horizon runs start from its initial state, not its final state.

The **check** above uses two 360-round development trajectories, not
a test set. See [the independent reproduction record](tools/replay-q15-banking-62001.txt).
On the reference device the mean validation accuracies at rounds 336, 342,
348, 354 and 360 were 91.44% (full B) and 91.30% (ten packets).
An exact numerical replay depends on the libraries, host BLAS and GPU.
The run stores a digest of every successive server target.

### One FTC-R4+ run without prior grid searches

After environment setup, run a fixed validation trajectory of the two-packet
update. Use either or both sizes. This command only requires the initial
inputs and development features. It explicitly keeps test inference off.
It runs all 360 rounds, including real packed uploads, decoding and error
feedback. The independent reference is read at the end of training. It
contains SHA-256 digests, not target outputs for the optimizer.

```bash
for M in q15 q30; do
  bash tools/prepare.sh "$W" "$M" banking 62001
  bash tools/run.sh "$W" "$M" banking check-r4
done
```

The program checks all 15 saved arrays including the server trajectory,
the uplink hashes, the broadcast hashes, the byte ledger and 5,000
validation predictions per model. Exact reproduction is sensitive to GPU,
linear algebra libraries and numerical settings. On other hardware retain
the arrays under `conv360/analysis/r4_check` and examine the first
discrepancy. A passing development check is not a test-set replication.

## Reproduce the training comparisons

The names `q15` and `q30` mean Qwen2.5-1.5B-Instruct with a final QKV
adapter and Qwen2.5-3B-Instruct with a final Q adapter. The two sites
differ. Comparing these models does not isolate the effect of scale.
Use one pair first, then repeat for the Cartesian product of
`q15 q30` and `massive clinc banking`. Prepare the same six seeds
in each case. The following commands use Bash arrays.

```bash
M=q15
T=banking
seeds=(62001 62002 62003 62004 62005 62006)
bash tools/prepare.sh "$W" "$M" "$T" "${seeds[@]}"

bash tools/run.sh "$W" "$M" "$T" original select
bash tools/run.sh "$W" "$M" "$T" original lock
bash tools/run.sh "$W" "$M" "$T" original confirm

bash tools/run.sh "$W" "$M" "$T" val
python tools/verify.py scan "$W/conv360/analysis" --models "$M" --tasks "$T"
bash tools/run.sh "$W" "$M" "$T" close
bash tools/run.sh "$W" "$M" "$T" held-features "${seeds[@]}"
bash tools/run.sh "$W" "$M" "$T" held
python tools/verify.py summary "$W/conv360/analysis" --models "$M" --tasks "$T" --output "$W/report/$M/$T"
```

For all six completed combinations, omit the last two filters and use a
different output directory. The verifier writes CSV files for the complete
rate scan, the chosen rates, per-seed endpoints, mean curves, stability
windows, paired differences and validation targets. It recomputes metrics
from predictions, checks each raw result against its manifest and accounts
for initialization, client uploads, common and unicast downlinks, headers
and feedback. Validation-only data can be inspected with `scan`. A grid
contains 9 methods × 6 seeds × 7 initial rates = 378 training trajectories
per model and task. Confirmation reruns 54 selected trajectories per pair.

### Data and optimization

| Split | Initialization | Federated | Validation | Test |
| --- | ---: | ---: | ---: | ---: |
| MASSIVE 1.1 | 5490 | 5932 | 1972 | 2883 |
| CLINC150 in scope | 6000 | 9000 | 3000 | 4500 |
| BANKING77 | 4000 | 5003 | 1000 | 3080 |

MASSIVE uses English initialization and Spanish and Chinese adaptation.
Each utterance ID is retained in only one language. Macro-F1 averages
over the labels present in the scored split (59 of 60 in this MASSIVE
test partition). CLINC150 and BANKING77 use their official test sets.
The 64 training partitions are assigned to 24 logical clients. Each
block of three rounds covers all clients, eight per round. Each client
performs two steps on eight examples per step. Seed IDs fix participation
and batches in advance. All methods use rank 32, a common initial
prediction function and a frozen classification head for local training.

| Method ID | Update |
| --- | --- |
| `avg` | Average the two factors separately |
| `ffa` | FFA-LoRA with a frozen random factor |
| `flex` | FlexLoRA with the shared rank as truncation rank |
| `rot` | FedRot-LoRA with full rotation alignment |
| `fedex` | FedEx-LoRA preserving the aggregation residual |
| `fedotab` | FedOTAB, alternating factor updates after round one |
| `fedsb` | Fed-SB with the initial-gradient subspace and no privacy noise |
| `right` | Full right factor with the same server optimizer as FedTwinCast |
| `fedtwincast` | Ten-packet server transmission and persistent baseline cache |

See `conv360/scripts/protocol.json` and `readout.json` for the two rate grids.
The original study also checks a constant-rate control with
`original direct`. With the shared readout, all methods use the same frozen
calibration predictions and class queries. The auxiliary score is a
function of the method's own effective matrix. There are no learned
parameters from the evaluation set. The one-time transmission of the
readout is counted. For both grids, a rate is selected per method,
model and task by averaging the final five validation accuracies over
the six seeds. Ties are broken by the stored grid order. Each selected
training path must replay its committed parameter hashes and predictions.

## Wireless transfer

After the shared-readout locks and held features are ready, run

```bash
bash tools/run.sh "$W" "$M" "$T" radio 62001 {0..14}
```

Repeat for all seeds and model-task pairs. The command evaluates all five
gain rules, including the unmodified gain, on the same target trajectory.
The fitted gain and joint decision are computed before the current
reception vector is used. The protected model is for inference only.
Independent baseline updates are compared on every round. Parameter errors
are stored for each terminal, rule and round. The validation and test
predictions at the 66 recorded checkpoints are retained for the baseline
and protected branches. All five branches have terminal-round predictions.
Each completed file has a digest. The 15 trace panels are repeated conditions,
not 15 independent estimates of model-training uncertainty.

## Transmission and inference controls

The ordinary FedTwinCast experiment sends **dense client updates**. The
separate rank-four upload extension retains a local compression residual.
Each participating client transmits four 32-dimensional FP16 directions,
8,192 two-bit coordinates and 128 FP16 scales. The message contains 2,560
payload bytes, or 2,672 bytes with both packet headers. There are eight
uploads per round. These client transmissions, the 8,432-byte downlink,
the one-time model and readout, and the separate reception receipts all
enter the total. Never compare downlink payload against bidirectional cost.

The following examples require a staged work folder with the six original
and shared-readout grids. Keep `W` and the seed array set as above.
The pilots use only training, initialization and validation examples. The
format selection is global. Its 72 trials span two rates, six formats and
six model-task pairs. A pilot with a dense broadcast does not certify the
accuracy of an actual packet run.

```bash
C="$W/conv360"
A="$C/analysis"
O="$W/report/complete"
mkdir -p "$O"
for M in q15 q30; do
  for T in massive clinc banking; do
    bash tools/run.sh "$W" "$M" "$T" screen-frame 62001
    for s in 62002 62003 62004 62005 62006; do
      bash tools/run.sh "$W" "$M" "$T" screen-frame "$s" c0
    done
  done
done
python tools/select_frame.py "$A" "$A/rank_choice.json"
python tools/decomposition.py "$C" --output "$O"
```

`decomposition.py` checks the terminal five **validation** scores at
a common initial rate of 0.004. It separates changing the readout, changing
only the downlink and changing only the uplink. The combined result must
come from a separate run. The rank-four run inherits the chosen rate from
the uncompressed-upload FedTwinCast grid for the same model and task.
For the total-byte comparison each other method trains for the longest
prefix that fits the budget. Retune its rate at that prefix, verify the
checkpoint against every preceding server digest, then measure test scores.

```bash
for M in q15 q30; do
  for T in massive clinc banking; do
    for phase in val held; do
      bash tools/run.sh "$W" "$M" "$T" low-rank "$phase"
    done
    for phase in val seal held; do
      bash tools/run.sh "$W" "$M" "$T" cap "$phase"
    done
  done
done
python tools/frame_check.py summary "$A" --output "$O"
python tools/budget_check.py summary "$A" --output "$O"
for p in original shared cap; do
  python tools/paired_accuracy.py "$C" --protocol "$p" --output "$O"
done
```

The paired audit compares 360-round endpoints and budget-limited endpoints
separately. It reports all six named competitors, the two additional controls,
and each difference by metric. Higher accuracy and macro-F1 are favorable.
Lower cross-entropy and bytes are favorable. Each comparison uses the same
seeds, participants and test rows. The simple interval resamples the six
seeds. A second sensitivity interval for accuracy also resamples the shared
test examples, with one common index draw for all seeds and methods per
replicate. The strongest named competitor is recomputed in each replicate
of the envelope. The fraction of positive bootstrap differences is descriptive.
It does not estimate the probability of winning on a new task.

### Development screens

`screen-basis 62001` runs the fixed-subspace compression diagnostic.
`screen-loss 62001` and `screen-shape 62001` run the two independent
training ablations. Run each on all six model-task combinations. See
[the loss rules](tools/LOSS_PROTOCOL.txt) and
[the server update rules](tools/SHAPE_PROTOCOL.txt). For each screen
use the corresponding selection file to supply the two names for its
second seed. The rules are never combined.

```bash
for what in loss shape; do
  python "tools/${what}_check.py" choose "$A" "$O"
  for M in q15 q30; do
    for T in massive clinc banking; do
      read -r ref trial < <(python -c 'import json,sys; print(*json.load(open(sys.argv[1]))["chosen"][sys.argv[2]])' "$A/${what}_choice.json" "${M}_${T}")
      bash tools/run.sh "$W" "$M" "$T" "screen-$what" 62002 "$ref" "$trial"
    done
  done
  python "tools/${what}_check.py" confirm "$A" "$O"
done
```

### Precision, sensitivity and server-update controls

Use this block after the six readout comparisons, rank choice and development
screens. The test rows in these extensions are the same official held-out
rows used in the initial comparison. Search beyond a boundary, development
of a new algorithm or reusing these rows never constitutes an independent
new test. For each stage, finish the validation grid and save its choice
before any evaluation of that choice on held-out examples. Sizes, round
limits, transport precision and actual header bytes are recorded separately.

```bash
for M in q15 q30; do
  for T in massive clinc banking; do
    for action in half-sb expand; do
      for phase in val seal held; do
        bash tools/run.sh "$W" "$M" "$T" "$action" "$phase"
      done
    done
    for phase in val held; do
      bash tools/run.sh "$W" "$M" "$T" single-frame "$phase"
      for arm in identity shaped; do
        TMC_ARM="$arm" bash tools/run.sh "$W" "$M" "$T" packet-shape "$phase"
      done
    done
    for phase in val seal held; do
      bash tools/run.sh "$W" "$M" "$T" tuned-frame "$phase"
    done
  done
done
python tools/milestones.py "$C" --output "$O"
python tools/half_check.py held "$A" "$O"
python tools/range_check.py held "$A" "$O"
python tools/single_check.py summary "$A" --output "$O"
python tools/packet_check.py held "$A" "$O"
python tools/tuned_check.py summary "$A" --output "$O"
python tools/augmented.py "$C" --protocol cap --output "$O"
python tools/strong.py "$C" "$O" --include-shape --include-tuned
python tools/evolution.py "$C" --output "$O" --include-tuned
```

- **Extended range.** For a boundary optimum, evaluate three additional
  learning rates on that side. Reuse the primary trials at interior optima.
- **Half precision.** Rerun Fed-SB with an actual FP16 payload in both
  directions. Retain both the equal-round budget and the longest prefix
  payable from the rank-four total budget. This is separate from using
  erasure codes for the wireless study.
- **One-packet uplink.** The training residual is client-local. It is not
  the decoder cache or an input to the test of candidate downlink gains.
  Two FP16 left vectors, 4,096 two-bit coefficients and 16 FP16 scales
  occupy 1,184 payload bytes, with one 56-byte header. The original LoRA
  adapter rank is still 32.
- **Optimizer controls.** The rank-four shape test compares matched
  rates. The single-frame grid uses a separate candidate menu and a
  six-seed validation lock. See [the frozen protocol](tools/FRAME_PROTOCOL.txt).
  Keep the original and the sensitivity results side by side. These
  exploratory arms receive extra development effort. They do not replace
  the symmetric seven-rate comparisons. The paired script recomputes the
  strongest named comparator within each draw. Its six-cell simultaneous
  interval applies a Bonferroni adjustment across the model/task cells
  for a fixed variant and comparison set only.

### Additional controls with frozen inputs

Run these after the shared readout, the upload screen, rate extension,
FP16 Fed-SB, the packet-shape study and the primary cap study. The same
training, development and test splits are reused. Training can take hours.
Keep all original runs for the paired comparisons.

```bash
for M in q15 q30; do
  for T in massive clinc banking; do
    for step in val seal held; do
      bash tools/run.sh "$W" "$M" "$T" transport "$step"
    done
    bash tools/run.sh "$W" "$M" "$T" factorial
    bash tools/run.sh "$W" "$M" "$T" skew
    bash tools/run.sh "$W" "$M" "$T" binary-frame val
  done
done
python tools/transport_check.py summary "$C" --output "$O"
python tools/factorial_check.py "$C" --scripts "$C/scripts" --output "$O"
python tools/skew_check.py "$C" --scripts "$C/scripts" --output "$O"
python tools/dual_check.py val "$A" --scripts "$C/scripts" --output "$O"
python tools/seed_check.py "$O" --cap
```

- **Transport controls.** Refit only the rate under the fixed rank-four
  byte cap. Use full rounds and charge for delivery of the final model.
  The additional FP16 and four-bit difference codecs are experimental
  wrappers for the baselines. Count the best score among all eligible
  representations on each cell. This gives competitors the benefit of
  choosing the representation in hindsight and is a stress test.
- **Attribution.** Read the three digits of the factorial code from left to
  right as server preconditioning, two-packet upload and ten-packet broadcast.
  A one activates that component. Compare one digit at a time while holding
  the other two, the rate, seed, data, and schedule fixed. Reuse the two
  matching arms from the packet study. Do not add their run counts twice.
- **Training allocations.** At Dirichlet concentrations 0.10 and 1.00,
  redistribute only the fine-tuning requests. The new allocations and
  minibatches are shared within pairs. The original settings, readout
  and evaluation items are fixed. This tests training heterogeneity on
  the same tasks. It does not establish transfer to a new population.
- **Adaptive one-frame screen.** The sender compares two encodings of the
  same residual-corrected update. The one-step residual can fall while
  the eventual classification score falls too. Consult the printed gate
  and `conv360/scripts/DUAL.txt`. Three of six cells had a non-negative
  accuracy change. The gate required four. Stop at validation. No test
  result for this screen is part of the study.
- **Seed sensitivity.** Keep the test set fixed. Omit each training seed
  and recompute the best comparator from the remaining five. The range
  of these six margins measures sensitivity to the omission. For the
  conditional bootstrap, the script enumerates all 46,656 ordered
  six-draw samples with replacement. This distribution excludes sampling
  uncertainty in the test requests.

### Fixed-configuration replication

Use a different cohort of six seeds, 62101 through 62106. Run this only
after the development grids, their locks and the original held comparisons
have been created. Use the existing work tree. Do not add these seeds to
the tuning grids. See [the protocol](conv360/scripts/FRESH.txt).

```bash
for M in q15 q30; do
  for T in massive clinc banking; do
    bash tools/run.sh "$W" "$M" "$T" fresh-prepare
    bash tools/run.sh "$W" "$M" "$T" fresh-train
  done
done
python tools/fresh_check.py "$C" --scripts "$C/scripts" --output "$O"
```

The first command creates the new initialization, attention statistics
and readout. The second trains the six study implementations, two internal
controls and FTC-R4+ at fixed rates. Use `fresh_fit.py` for training as in
the wrapper. Its independent schedule check does not require a learning-rate
sweep on new seeds. Expect 324 trajectories of 360 rounds. Score this
cohort separately. The examples in the test split have not changed.
The two-way resampling shares the request indices and seed draws across
methods, then reselects the strongest comparator. The simultaneous interval
adjusts for six model-task pairs within a fixed comparison set.

### A tighter budget and a second endpoint

The 240-round analysis is exploratory. It follows inspection of the first
cohort. The rule was frozen before reading the replication outcomes. The
limit in each cell is the total of 360 FP16 Fed-SB rounds, including its
initialization cost. For FTC-R4+ use the last scheduled checkpoint that
fits. Do not search the accuracy curve or interpolate a new operating point.
The next recorded checkpoint exceeds the cap. Apply this cost rule to both
seed cohorts. This comparison fixes a delivery limit, not convergence.
See `conv360/scripts/LOWCAP.txt` for the protocol and timing.

Rerun the baseline rate grids at this limit for the first cohort only.
Check each run against the budget including the last delivery. Do not
assign a score to a format if even one round cannot fit. Keep the
original locked FP16 Fed-SB result as well as the endpoint-selected
version. Refit no FTC parameters on the narrower budget.

```bash
for M in q15 q30; do
  for T in massive clinc banking; do
    for step in val seal held; do
      bash tools/run.sh "$W" "$M" "$T" narrow "$step"
    done
  done
done
python tools/checkpoint_check.py "$C" --scripts "$C/scripts" --output "$O" --both
python tools/narrow_check.py summary "$C" --scripts "$C/scripts" --output "$O"
```

### Transfer the chosen rates to new seeds

Run the initial wide and narrow budget studies and the fixed-configuration
replication first. Use the two schedules in `conv360/scripts/CARRY.txt` to
evaluate the same FTC-R4+ configuration in both cohorts. The two budgets
are the total cost of FTC-R4+ at 360 rounds and that of half-precision
Fed-SB at 360 rounds. The first cohort supplies the validation choices.
The second cohort uses these choices unchanged. The audit checks the
rate tables against the recorded locks before it reads the scores.

```bash
for band in wide tight; do
  python tools/carry_rates.py "$C" "$band" --scripts "$C/scripts"
  for M in q15 q30; do
    for T in massive clinc banking; do
      bash tools/run.sh "$W" "$M" "$T" carry "$band"
    done
  done
done
python tools/delivery_check.py "$C" --scripts "$C/scripts" --output "$O"
python tools/strict_wins.py "$O" --output "$O" --cohorts initial replicate --rules fixed wide tight
python tools/metric_bands.py "$C" --tables "$O" --output "$O"
```

Read `delivery_envelope.csv` as a comparison against six competitors.
For each metric use the strongest observed alternative in that cell,
including every feasible encoding. The upper envelope is an evaluation
benchmark. It does not prescribe choosing a deployable method using test
scores. The columns `lower`, `joint_lower` and `both_lower` describe the
accuracy gap at marginal 95%, six comparisons per budget and twelve
comparisons across both budgets, respectively. Both adjustments use
Bonferroni within a cohort. The two sets of training seeds share test
examples. Avoid treating the 12 cells in a cohort as independent.
A training round, a transmitted byte and a unit of compute quantify
different resources.

The supplementary files `metric_intervals.csv` and `request_changes.csv`
use the same method pool as `strict_units.csv`. In these three tables
higher is better for every advantage, including peer CE minus FTC CE.
The columns `lower` and `upper` use 5,000 paired resamples of training
seeds and requests. Within each resample reselect the strongest peer
separately for each metric, recomputing macro F1 over classes with test
support. The supplementary `adj_` interval uses 18 comparisons within
one cohort and one resource rule (six task-model pairs and three metrics).
The `seed_` columns condition on the official test requests and enumerate
all 46,656 ordered draws of six seeds with replacement. These describe
uncertainty in the given experiments. They do not measure variability
over independent populations, and tail quantiles have limited resolution.
For the tight 240-round checkpoint, only aggregate cross-entropy was
recorded. Its crossed bounds stay empty. Do not substitute final losses.
For the selected accuracy peer, bin k in the change table counts requests
with k minus 6 net corrections over the six matched trials. Each advantage
is a difference in outcomes at fixed training conditions, distinct from
the parameter protection claim.

### Server orientation diagnostic

This separate study was proposed after seeing one of the fixed-seed
replication cells. Its only scored inputs are development predictions.
Keep the earlier cohorts, including all negative or tied outcomes, frozen.
Follow `conv360/scripts/ORIENT.txt`. The development pass compares 12
settings on two original seeds. The selection criterion chooses one
common setting. If it advances, confirm only that setting on the other
four validation plans, using the original real ten-packet decoder.

```bash
for M in q15 q30; do
  for T in massive clinc banking; do
    bash tools/run.sh "$W" "$M" "$T" orientation dev
  done
done
python tools/orientation_check.py dev "$C" --output "$O"
if [ -f "$C/scripts/pick_orientation.json" ]; then
  for M in q15 q30; do
    for T in massive clinc banking; do
      bash tools/run.sh "$W" "$M" "$T" orientation paired
    done
  done
  python tools/orientation_check.py paired "$C" --output "$O"
fi
```

Apply the numerical thresholds in `ORIENT.txt`. Stop this branch on a
failed gate. An additional cohort may run only if both checks pass.
The post-selection runs use fresh training randomness and reuse the
official test items. Use the same learning rate for the selected setting
and its matched control, including any exact duplicate of the old method.
Keep the original replication tables unchanged.

```bash
python tools/guard_gate.py "$C" --tables "$O"
if [ -f "$C/scripts/guard_choice.json" ]; then
  for M in q15 q30; do
    for T in massive clinc banking; do
      bash tools/run.sh "$W" "$M" "$T" guard prepare
      bash tools/run.sh "$W" "$M" "$T" guard train
    done
  done
  python tools/guard_check.py "$C" --scripts "$C/scripts" --output "$O"
fi
```

### Coded delivery and fixed-target studies

For each model-task pair, replay all 15 long packet panels on each seed
and add the two coded Fed-SB controls. These controls send a complete
middle factor using ten erasure-coded packets. Recovery requires six FP32
or three FP16 packets. On failure the client retains the last recoverable
matrix. Both coding choices and the fallback are study-specific extensions
of Fed-SB. The no-loss FP32 check precedes the paired runs.

```bash
for M in q15 q30; do
  for T in massive clinc banking; do
    for s in "${seeds[@]}"; do
      for mode in original-radio radio low-radio shaped-radio; do
        bash tools/run.sh "$W" "$M" "$T" "$mode" "$s" {0..14}
      done
    done
    for arm in original shared; do
      bash tools/run.sh "$W" "$M" "$T" coded-sweep "$arm" --tasks "$T"
    done
  done
done
for mode in original shared low shaped; do
  python tools/radio_check.py "$C" --arm "$mode" --output "$O"
done
for arm in original shared; do
  python tools/coded_check.py "$C" --arm "$arm" --output "$O"
done
python tools/coded_check.py "$C" --arm shared --compare low --output "$O"
python tools/coded_check.py "$C" --arm shared --compare shaped --output "$O"
```

The separate fixed-target replay samples 24 target versions from a
360-round original trajectory. All receiver policies see the same targets
and packet masks. This is a controlled decoder study, separate from online
training. The optional bands compare additional receiver-side projections
with and without the new gains. An unchanged packet length alone does not
mean that two methods conveyed the same information. Keep the paired
control that uses the same projection labels but ignores the new gains.

Set `CELL` to the measurement archive identified in [ATTRIBUTION.md](ATTRIBUTION.md).

```bash
python tools/prepare_delivery.py "$W" "$CELL"
for M in q15 q30; do
  for T in massive clinc banking; do
    bash tools/run.sh "$W" "$M" "$T" fixed-target
    for s in "${seeds[@]}"; do
      bash tools/run.sh "$W" "$M" "$T" bands "$s"
    done
  done
done
python tools/band_check.py "$C" --output "$O"
```

## Replot the comparisons

Use the verified CSVs in the results archive, or produce the same named
tables from the checks above. Point `FTC_TABLES` to the directory that
directly contains `evo_curves.csv` and `evo_windows.csv`.
The figure source uses Python, NumPy, Matplotlib and a locally installed
Times New Roman font. Fonts are not distributed. The example below assumes
the results archive was extracted to `$R`. The input directory is read
only. Set `FTC_FIGURES` to a new output directory. Each chart has a vector
PDF, an SVG, a 720 dpi PNG and a point-by-point CSV with source row keys.

```bash
export FTC_TABLES="$R/conv360/tables/readout"
export FTC_FIGURES="$W/report/plots"
python plottables/journal.py
python plottables/impact.py base all skew factor
python plottables/extended.py cap stress primary opt binary
python plottables/replication_plot.py validation replicate
python plottables/outcomes.py strict
if [ -f "$FTC_TABLES/orientation_paired_grid.csv" ]; then python plottables/outcomes.py gate; fi
if [ -f "$FTC_TABLES/guard_envelope.csv" ]; then python plottables/outcomes.py guard; fi
python plottables/traffic.py profile repeat
python plottables/delivery_plot.py initial replicate gain limits paired safety
python plottables/delivery_plot.py risk:original risk:shared risk:low risk:shaped
python plottables/dossier.py air:original air:shared air:low air:shaped
```

Read the three blue series by their markers and line styles. They refer
to the original downlink, its rank-four upload and the regularized server
update. Different model sizes, tasks and training seeds are never stacked
into a single synthetic run.

## License and data attribution

Original code © 2026 FedTwinCast authors, [MIT](LICENSE). See
[ATTRIBUTION.md](ATTRIBUTION.md) for the separate terms of the trace data
and the upstream sources. The repository contains no account credentials,
raw text corpora or model weights.
