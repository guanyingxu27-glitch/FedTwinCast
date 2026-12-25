from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys

import numpy as np

src = Path(__file__).resolve().parents[1]
project = src.parent


def signature(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def put(path, payload):
    require(path.resolve() == path, f"Unexpected link at {path.name}")
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        require(path.read_bytes() == payload, f"Different {path.name}. Use an empty workspace.")
        return
    with path.open("xb") as f:
        f.write(payload)


def validate_actions(path, config, binding, model):
    require(signature(path) == binding["actions"][model], "Action file changed")
    with np.load(path, allow_pickle=False) as z:
        expected = set()
        for task in config["tasks"]:
            lock = binding["locks"][model + "_" + task]
            for seed in config["seeds"]:
                for panel in range(config["links"]):
                    key = f"{task}_{seed}_{panel:02d}_"
                    expected.update(key + name for name in ("hash", "target", "wire", "codes", "idx"))
                    h = z[key + "hash"]
                    require(h.dtype == np.uint8 and h.shape == (12, 32), key + "hash")
                    require(h[1].tobytes().hex() == binding["transfer"], key + "script")
                    require(h[2].tobytes().hex() == lock["sha256"], key + "lock")
                    require(int(z[key + "idx"]) == lock["index"], key + "rate")
                    codes = z[key + "codes"]
                    require(codes.shape == (360, 2, 12) and codes.dtype == np.uint16, key + "shape")
                    require(not codes[:13].any() and codes.max() < 1024, key + "codes")
                    for name, shape in (("target", (360, 32)), ("wire", (360, 3, 32))):
                        value = z[key + name]
                        require(value.shape == shape and value.dtype == np.uint8, key + name)
        require(set(z.files) == expected and len(z.files) == len(expected), "Unexpected records")


def prepare(work, fresh):
    require(__debug__, "Run with assertions enabled")
    require(work.is_absolute() and not work.is_relative_to(project), "Use a separate work directory")
    require((work / ".fedtwincast").is_file(), "Run tools/stage.py first")
    box = work / "paired360"
    conf = src / "code/protocol.json"
    protocol = json.loads(conf.read_bytes())
    pins = json.loads((src / "reference/manifest.json").read_bytes())
    require(signature(conf) == pins["protocol"], "Unexpected protocol")
    mask = work / "conv360/analysis/masks360.npz"
    require(signature(mask) == protocol["masks"], "Unexpected masks")
    components = ["conv360/scripts/transfer.py", "conv360/scripts/original.py", "src/feedback.py"]
    for name in components:
        raw = (project / name).read_bytes()
        rendered = raw.replace(b"/dev/shm/", str(work / "cache").encode()+b"/").replace(b"/root/tmc190", str(work).encode())
        require((work / name).read_bytes() == rendered, "Staged source differs from checkout: " + name)
    put(box / "evidence/masks360.npz", mask.read_bytes())
    put(box / "code/protocol.json", conf.read_bytes())
    for f in sorted((src / "code").glob("*.py")):
        raw = f.read_bytes()
        if f.name != "install.py":
            raw = raw.replace(b"/root/tmc190", str(work).encode())
        compile(raw, str(f), "exec")
        put(box / "code" / f.name, raw)
    for f in sorted((src / "reference").glob("*")):
        if f.suffix in (".json", ".csv"):
            put(box / "reference" / f.name, f.read_bytes())
    sealed = box / "sealed"
    sealed.mkdir(exist_ok=True)
    current = {name: signature(work / name) for name in components}
    mode = "fresh" if fresh else "archived"
    put(box / "mode.txt", (mode+"\n").encode())
    if fresh:
        binding = dict(transfer=current[components[0]], locks={}, actions={})
        for model in protocol["models"]:
            for task in protocol["tasks"]:
                key = model + "_" + task
                f = work / "conv360/locks" / (key + ".json")
                binding["locks"][key] = dict(index=json.loads(f.read_bytes())["picks"]["fedtwincast"], sha256=signature(f))
        subprocess.run([sys.executable, "-B", str(box / "code/anchors.py"), str(work / "conv360"), str(sealed)], check=True)
        for model in protocol["models"]:
            binding["actions"][model] = signature(sealed / (model + "_actions.npz"))
    else:
        binding = pins["historical"]
        for model in protocol["models"]:
            name = model + "_actions.npz"
            put(sealed / name, (src / "sealed" / name).read_bytes())
    for model in protocol["models"]:
        validate_actions(sealed / (model+"_actions.npz"), protocol, binding, model)
    binding.update(mode=mode, runtime=current)
    put(box / "binding.json", (json.dumps(binding, sort_keys=True, indent=2)+"\n").encode())
    short = src / "sealed/table4_sealed.npz"
    require(signature(short) == pins["short"], "Short replay data mismatch")
    put(sealed / short.name, short.read_bytes())
    for f in sorted((src / "evidence/ledger").glob("*.csv")):
        put(box / "evidence/ledger" / f.name, f.read_bytes())
    for name in ("table4", "results", "capacity", "clock_inputs", "cpu", "solo", "switch", "logs", "tables", "plots"):
        target = box / name
        target.mkdir(exist_ok=True)
        require(target.resolve() == target, "Unexpected workspace link")
        if name in ("logs", "tables", "plots"):
            continue
        link = box / "evidence" / name
        if not link.exists():
            link.symlink_to(target, target_is_directory=True)
        require(link.resolve() == target, "Unexpected evidence link")
    print("Prepared", mode, "long replay at", box)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Install paired evaluation into a staged Linux worktree")
    parser.add_argument("work", type=Path)
    parser.add_argument("--fresh", action="store_true", help="Use the selections produced by original-radio in this worktree")
    args = parser.parse_args()
    if (project / ".fedtwincast").exists():
        parser.error("Launch the installer from the source checkout")
    work = args.work.resolve()
    if os.name != "posix" or not re.fullmatch("/[0-9A-Za-z_./-]+", str(work)):
        parser.error("Use a Linux worktree with a simple absolute path")
    prepare(work, args.fresh)
