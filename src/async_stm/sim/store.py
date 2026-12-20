"""Project-local atomic files and deterministic replay of sealed jobs."""
import json
from pathlib import Path

import torch

from .schedule import digest
from .server import fingerprint


def read(path):
    return json.loads(Path(path).read_text())


def write(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(content)
    temp.replace(path)


def dump(path, data):
    write(path, json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True)+"\n")


def lines(path, rows):
    write(path, "".join(json.dumps(r, allow_nan=False)+"\n" for r in rows))


def verify(path, data):
    if path.exists():
        if read(path) != data:
            raise RuntimeError(f"checkpoint fingerprint changed: {path}")
    else:
        dump(path, data)


def save_tensors(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_state(folder, key, device):
    state = torch.load(folder/(key+".pt"), map_location=device, weights_only=True)
    if fingerprint(state) != key:
        raise ValueError("snapshot checksum mismatch")
    return state


class Journal:
    """Rebuild queues, heap, buffers and weights from deterministic input + launch records.

    Results (including actual measured durations) remain sealed until their own arrival.
    No episode is re-executed if its JSON marker was atomically published.
    """
    def __init__(self, folder, compute):
        self.folder, self.compute = folder, compute
        self.replayed = 0

    def __call__(self, job, state):
        stem = self.folder/f"A{job.agent}-{job.seq}"
        marker, payload = stem.with_suffix(".json"), stem.with_suffix(".pt")
        if marker.exists():
            entry = read(marker)
            if entry["job"] != vars(job):
                raise ValueError(f"replay diverged: {marker}")
            packet = None
            if entry["payload"]:
                if digest(payload) != entry["payload"]:
                    raise ValueError("corrupt packet")
                packet = torch.load(payload, map_location="cpu", weights_only=True)
            self.replayed += 1
            return entry["metrics"], packet, entry["dynamic_ms"]
        metrics, packet, duration, trace = self.compute(job, state)
        if packet is not None:
            save_tensors(payload, packet)
        dump(marker, dict(job=vars(job), metrics=metrics, dynamic_ms=duration,
                          payload=digest(payload) if packet is not None else None, trace=trace))
        print(stem, job.task, "base", job.base, "won", metrics["success"],
              "packet", packet is not None, "D_ms", duration, flush=True)
        return metrics, packet, duration
