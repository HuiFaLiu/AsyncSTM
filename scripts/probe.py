"""Paired engineering probe on frozen train trajectories, never a transfer score."""
import argparse
import hashlib
import time

from async_stm.benchmarks.alfworld.online import (
    Path, json, load_model, seed_for, torch,
)
from async_stm.client.action_stm import (
    action_loss, chunks, compression_stats, decode, install, pack, pull, update,
)


@torch.no_grad()
def checksum(params):
    h = hashlib.sha256()
    for p in params:
        h.update(p.detach().contiguous().view(torch.uint8).cpu().numpy())
    return h.hexdigest()


@torch.no_grad()
def score(model, record):
    total, n = 0., 0
    for step in record["steps"]:
        count = len(step["action_ids"])
        if count:
            total += action_loss(model, step, list(range(count))).item()
            n += count
    return total/n


def elapsed(start):
    torch.cuda.synchronize()
    return (time.perf_counter()-start)*1000


def main(folder):
    output = folder / "probes"
    output.mkdir(exist_ok=True)
    files = sorted(folder.glob("[0-9][0-9][0-9][0-9].json"))
    candidates = [p for p in files if chunks(json.loads(p.read_text()))]
    if not candidates:
        print("no eligible trajectories", folder)
        return
    meta = json.loads((folder/"run_manifest.json").read_text())
    model, tok = load_model()
    params = list(model.parameters())
    before = checksum(params)
    target = json.loads(files[(files.index(candidates[0])+1) % len(files)].read_text())
    x = torch.tensor([target["steps"][0]["prefix"]], device=model.device)
    @torch.no_grad()
    def logits():
        return model(x, use_cache=False, logits_to_keep=1).logits.float()
    zero = logits()
    heads = install(model)
    assert torch.equal(zero, logits())
    for p in candidates:
        result = output/p.name
        if result.exists():
            continue
        record = json.loads(p.read_text())
        assert all(tok.decode(s["action_ids"]) == s["raw"] for s in record["steps"] if s["action_ids"])
        pull(heads)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        delta, stats = update(model, heads, record)
        stats.update(game=record["game"], train_ms=elapsed(start), probe_game=target["game"])
        if delta is not None:
            start = time.perf_counter()
            packet = pack(delta, seed_for(meta["seed"], record["game"], "svd"))
            stats.update(pack_ms=elapsed(start))
            stats.update(compression_stats(delta, packet))
            decoded = decode(packet, model.device)
            pull(heads, delta)
            stats["ce_full"] = score(model, record)
            pull(heads, decoded)
            stats["ce_decoded"] = score(model, record)
            pull(heads, {k: .5*w for k, w in decoded.items()})
            stats["logit_max"] = (logits()-zero).abs().max().item()
            pull(heads)
            assert torch.equal(zero, logits())
        stats["peak_bytes"] = torch.cuda.max_memory_allocated()
        assert not any(p.requires_grad or p.grad is not None for p in model.parameters())
        tmp = result.with_suffix(".tmp")
        tmp.write_text(json.dumps(stats))
        tmp.replace(result)
        print(p.name, stats, flush=True)
    after = checksum(params)
    assert before == after
    (output/"verified.txt").write_text(f"Frozen model before and after: {before}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
