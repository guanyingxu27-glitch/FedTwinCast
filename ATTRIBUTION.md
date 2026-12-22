# Data, third-party material and scope

## Packet reception traces

The binary reception windows in `conv360/masks360.npz` are derived from
Sebastian Grøsvik, Simon Raffeck, Stanislav Lange, Tobias Hoßfeld, Thomas
Zinner and Stefan Geißler, [Dataplane Performance Comparison of 5G gNB
Implementations, v1](https://zenodo.org/records/19898507), 2026.
The underlying dataset and these derived packet windows are available under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The authors of the
source dataset have no connection with or responsibility for this adaptation.

We corrected the delay offset per trace using the first percentile over the
first 4,000 packets. The preamble supplied the common prior. A gap of 1,000
packets separates it from the 15,000-packet evaluation segment. Each of 360
disjoint segments contains one ten-packet window centered to the lower
integer offset. A packet is timely when its timestamp is present and
within 8 ms of the first transmission of that window. We stored the bits,
integer trace assignments, group names, window indices, common prior,
recovered prefix and feedback lengths for 15 panels of 24 logical clients.
No original traffic payloads, raw capture timestamps or network addresses
are included. These are traces used in a simulation. No phone executed the
model. `conv360/scripts/windows.py` documents the conversion of the aligned
measurements. Replay starts with the distributed file and does not require
the authors' intermediate aligned arrays.

The separate `conv360/links24.npz` file contains the 24-version
evaluation windows, hardware identifiers and common training windows
from the same gNB data, under the same attribution and CC BY 4.0 terms.
Those windows are used to reconstruct the fixed-target simulations.

For the cellular fixed-target controls, download the
[original CellReplay measurement archive](https://raw.githubusercontent.com/williamsentosa95/cellreplay/2ca662cb01a222dd7fcc10f9ed79293803b4ef21/traces/cellular-traces.zip)
from [the authors' repository](https://github.com/williamsentosa95/cellreplay/tree/2ca662cb01a222dd7fcc10f9ed79293803b4ef21).
Pass its local filename as `CELL` to the command in the README.
The archive is excluded from this release. Its SHA-256 is
`1c69bfec9bea73814c56304ddd166c9975bbbd642e5d64428a06f6e57f395be3`.
The reconstruction uses six delay traces at 25, 30 and 40 ms, checks the
input digest and verifies all 33 reception histories after reconstruction.

## Text and models

No pretrained weights or text corpora are included. See the immutable
checksums and upstream sources in [sources.json](sources.json). Access and
use of Qwen2.5-1.5B-Instruct, Qwen2.5-3B-Instruct, MASSIVE, CLINC150 and
BANKING77 are governed by their respective upstream terms. Review those
terms independently, including the model-specific terms for 3B.

## Software

This research artifact contains the project's implementations of the
compared methods. It does not include official baseline repositories.
The code by FedTwinCast authors is provided under the [MIT License](LICENSE).
That grant concerns the original software in this repository. The traces
have a separate license. Model weights, text data and third-party libraries
are obtained separately and retain their upstream terms.

'conv360/links-audit.npz' is the same 24-version gNB panel with its original numerical indices, windows and observability flags (same attribution and CC BY 4.0). It preserves the byte-level identity required for the independent verification. No CellReplay archive is included.
