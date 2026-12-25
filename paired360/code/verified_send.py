from dataclasses import dataclass

import baseline
import dual
import numpy as np


@dataclass(frozen=True)
class Transmission:
    packets: tuple
    fallback: bool
    reason: str


def prepare(verified_original, trial, groups, selected, version):
    if not __debug__:
        raise RuntimeError("Run the packet verifier with assertions enabled")
    baseline_frames = tuple(bytes(packet) for packet in verified_original)
    if len(baseline_frames) != len(baseline.PAID):
        raise ValueError("Incomplete baseline")
    for j, (packet, count) in enumerate(zip(baseline_frames, baseline.PAID), 1):
        rows, control = dual.parse(packet, version, j, baseline.VER)
        if rows != count or control != baseline.codeid(baseline.CFG):
            raise ValueError("Invalid baseline profile")
    active = tuple(groups)
    flags = np.asarray(selected)
    if (not active or sorted(set(active)) != list(active) or active[0] < 0 or active[-1] >= 12
            or flags.shape != (len(active),) or not np.isin(flags, (0, 1)).all()):
        raise ValueError("Invalid group selection")
    flags = flags.astype(bool)
    if not flags.any():
        return Transmission(baseline_frames, False, "No group selected")
    try:
        edits = tuple(bytes(packet) for packet in trial)
        old, new, packed = dual.roundtrip(baseline_frames, edits, active, flags, version)
        if tuple(map(len, packed)) != tuple(map(len, baseline_frames)):
            raise ValueError("Payload lengths differ")
        for j, packet in enumerate(packed, 1):
            ids, left, right = dual.unpack(packet, version, j)
            if ids != active or left != old[j - 1] or right != new[j - 1]:
                raise ValueError("Decoder verification disagrees")
        return Transmission(tuple(bytes(packet) for packet in packed), False, "Checked dual payload")
    except (ValueError, AssertionError, OverflowError, IndexError) as exc:
        return Transmission(baseline_frames, True, type(exc).__name__ + ": " + str(exc)[:180])
