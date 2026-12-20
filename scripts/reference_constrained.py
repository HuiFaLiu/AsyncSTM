"""Resumable frozen train-only preflight. No reference labels are passed to policies."""
import argparse
import importlib.metadata
import sys
from async_stm.benchmarks.alfworld import online
from async_stm.benchmarks.alfworld.online import (
    CONFIG, Path, csv, digest, generate, json, load_model, os, sample, torch,
)


from async_stm.benchmarks.alfworld.constrained import episode
from async_stm.benchmarks.alfworld import constrained

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--per-class", type=int, default=5, help="0 for the complete train split")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    with args.ids.open() as f:
        games = sample(list(csv.DictReader(f)), "train", args.per_class, args.seed)
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    path = Path(os.environ["QWEN_DIR"])
    meta = dict(model=str(path), seed=args.seed, split="train", per_class=args.per_class,
                data=os.environ["ALFWORLD_DATA"], gpu=torch.cuda.get_device_name(),
                versions={k: importlib.metadata.version(k) for k in
                          ("torch", "transformers", "textworld", "numpy", "accelerate")},
                sha256={str(p): digest(p.read_bytes()) for p in [
                    args.ids, CONFIG, Path(online.__file__), Path(constrained.__file__), Path(__file__), *path.glob("*.json")]},
                python=sys.version, order=[g["game"] for g in games])
    manifest = folder / "run_manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != meta:
            raise RuntimeError("resume fingerprint changed")
    else:
        manifest.write_text(json.dumps(meta, indent=2))
    model, tok = load_model()
    assert not any(p.requires_grad for p in model.parameters())
    generate(model, tok.encode("Hello"), {tok.eos_token_id})
    for i, row in enumerate(games):
        path = folder / f"{i:04}.json"
        if path.exists():
            if json.loads(path.read_text())["game"] != row["game"]:
                raise ValueError("resume ID mismatch")
            continue
        record = episode(model, tok, row, args.seed)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, separators=(",", ":")))
        tmp.replace(path)
        print(i, row["task"], record["success"], len(record["steps"]),
              sum(s["legal"] for s in record["steps"]), record["prefill_tokens"],
              record["decode_tokens"], round(record["wall_s"], 2), flush=True)


if __name__ == "__main__":
    main()
