from __future__ import annotations

from pathlib import Path

import torch

from async_stm.benchmarks.alfworld import parse_goal
from async_stm.client import (
    AGNTTTUpdater,
    GradientClipper,
    ShortTermMemoryExtractor,
    ShortTermMemoryWindow,
    average_normalized_gradients,
    derive_reflection,
)
from async_stm.core import PROJECT_ROOT, seed_everything
from async_stm.models import backbone_choices, chat_template_kwargs, get_backbone
from async_stm.models.ltm_router import ArrowRouter, LoraManager, MBClustering
from async_stm.server import ConflictAwareAggregator, ResidualConflictAwareAggregator


def test_project_root_points_to_repo():
    assert (PROJECT_ROOT / "pyproject.toml").is_file()
    assert (PROJECT_ROOT / "src" / "async_stm").is_dir()


def test_seed_everything_reproducible():
    seed_everything(123)
    a = torch.randn(4)
    seed_everything(123)
    b = torch.randn(4)
    assert torch.allclose(a, b)


def test_backbone_registry():
    choices = backbone_choices()
    assert "qwen2_5_7b" in choices
    spec = get_backbone("qwen2.5-7b-instruct")
    assert spec.key == "qwen2_5_7b"
    assert spec.checkpoint_path == Path(PROJECT_ROOT) / "checkpoints" / "qwen2_5_7b_instruct"
    assert chat_template_kwargs("qwen3_8b") == {"enable_thinking": False}
    assert chat_template_kwargs("qwen2_5_7b") == {}


def test_stm_window_and_reflection():
    win = ShortTermMemoryWindow(window_size=2)
    win.add("obs1", "go to desk 1", derive_reflection("obs1", "go to desk 1", "obs2"))
    win.add("obs2", "take mug 1", derive_reflection("obs2", "take mug 1", "obs3", succeeded=True))
    assert len(win) == 2
    ext = ShortTermMemoryExtractor(window_size=2)
    ext.add_observation("obs1", "act1", "ref1")
    assert "obs1" in ext.get_window_text()


def test_agn_gradient_helpers():
    g1 = {"w": torch.tensor([[3.0, 4.0]])}
    g2 = {"w": torch.tensor([[6.0, 8.0]])}
    avg, mean_norm = average_normalized_gradients([g1, g2])
    assert abs(mean_norm - 7.5) < 1e-5
    assert torch.allclose(avg["w"], torch.tensor([[4.5, 6.0]]), atol=1e-5)

    clipper = GradientClipper()
    clipped = clipper.clip_global_norm({"w": torch.tensor([[3.0, 4.0]])}, max_norm=2.5)
    assert abs(torch.norm(clipped["w"]).item() - 2.5) < 1e-5
    assert AGNTTTUpdater(last_n_layers=2).last_n_layers == 2


def test_capa_and_residual_capa():
    global_params = {"w": torch.zeros(4)}
    clients = [
        {"w": torch.tensor([1.0, 1.0, 0.5, 0.0])},
        {"w": torch.tensor([1.0, 1.0, -0.5, 0.0])},
    ]
    capa = ConflictAwareAggregator()
    new_g, stats = capa.aggregate(clients, global_params)
    assert stats["num_clients"] == 2
    assert "w" in new_g

    res_capa = ResidualConflictAwareAggregator()
    new_g_res, diag = res_capa.aggregate(clients, global_params)
    assert diag["is_residual_capa"] is True
    assert diag["before_conflicts"] == 1
    assert diag["after_conflicts"] == 0
    assert torch.allclose(new_g_res["w"][:2], torch.tensor([1.0, 1.0]), atol=1e-5)


def test_alfworld_goal_parser():
    goal = parse_goal("Your task is to: put a clean mug in cabinet.")
    assert goal.task_type == "Clean"
    assert goal.target_object == "mug"
    assert goal.destination == "cabinet"
    assert goal.prep_action == "clean"


def test_ltm_router_sign_alignment_and_cluster_clamp(tmp_path):
    mgr = LoraManager(lora_dir=str(tmp_path))
    for i in range(3):
        mgr.create_dummy_lora(f"expert_{i}", in_features=16, out_features=16, rank=4)
    # Clamping: n_clusters=4 with M=3 experts must not crash KMeans
    mbc = MBClustering(n_clusters=4, random_state=42)
    mbc.fit(mgr)
    assert mbc.n_clusters == 3
    assert len(mbc.get_cluster_labels()) == 3

    # Cross-layer sign alignment: opposing signs on two layers must not cancel out
    import numpy as np

    router = ArrowRouter(layer_range=(-4, None))
    v = np.array([0.6, 0.8, 0.0, 0.0])
    aligned_mean = router._align_layer_prototypes([v, -v])
    assert abs(float(np.linalg.norm(aligned_mean)) - 1.0) < 1e-6

    vec = torch.zeros(1, 8)
    vec[0, 0] = 1.0
    b_vec = torch.zeros(8, 1)
    b_vec[0, 0] = 1.0
    peft_weights = {
        "model.layers.0.self_attn.q_proj.lora_A.weight": vec,
        "model.layers.0.self_attn.q_proj.lora_B.weight": b_vec,
        "model.layers.1.self_attn.q_proj.lora_A.weight": vec,
        "model.layers.1.self_attn.q_proj.lora_B.weight": b_vec,
    }
    proto = router._extract_peft_prototype(peft_weights)
    assert abs(float((proto ** 2).sum()) - 1.0) < 1e-5
