"""
Residual Conflict-Aware Projection Aggregator (Residual-CAPA / Center-CAPA).

Resolves the "Language Modeling Masking Effect" in high-dimensional LLM parameter space.
Decomposes client updates into:
    Delta_k = Mean_Delta + delta_k
Preserves consensual task/language adaptation in Mean_Delta, while applying CAPA
projection onto task-divergent private residuals delta_k.
"""

from typing import Dict, List, Optional, Tuple
import torch

from .capa import ConflictAwareAggregator


class ResidualConflictAwareAggregator(ConflictAwareAggregator):
    """Residual-CAPA Aggregator (Center-CAPA)."""

    def __init__(
        self,
        device: torch.device = None,
        per_layer_similarity: bool = False,
        epsilon: float = 1e-8,
        residual_weight: float = 1.0,
    ):
        super().__init__(device=device, per_layer_similarity=per_layer_similarity, epsilon=epsilon)
        self.residual_weight = residual_weight

    def aggregate(
        self,
        client_params: List[Dict[str, torch.Tensor]],
        global_params: Dict[str, torch.Tensor],
        client_weights: Optional[List[float]] = None,
    ) -> Tuple[Dict[str, torch.Tensor], dict]:
        """Override ConflictAwareAggregator.aggregate to perform Residual-CAPA."""
        return self.aggregate_residual(client_params, global_params, client_weights)

    def aggregate_residual(
        self,
        client_params: List[Dict[str, torch.Tensor]],
        global_params: Dict[str, torch.Tensor],
        sample_sizes: Optional[List[float]] = None,
    ) -> Tuple[Dict[str, torch.Tensor], dict]:
        """
        Decomposes updates into shared common mean and private residuals.
        Applies CAPA conflict detection and projection onto the private residuals.
        """
        if not client_params:
            return global_params, {
                "num_clients": 0,
                "num_conflicts": 0,
                "before_conflicts": 0,
                "after_conflicts": 0,
                "before_cosines": [],
                "after_cosines": [],
                "weights": [],
                "is_residual_capa": True,
            }

        K = len(client_params)
        keys = list(global_params.keys())

        # 1. Compute raw deltas relative to global_params
        deltas = self.compute_deltas(client_params, global_params)

        # 2. Determine aggregation weights
        if sample_sizes is None or sum(sample_sizes) <= 0:
            weights = [1.0 / K] * K
        else:
            total = sum(sample_sizes)
            weights = [s / total for s in sample_sizes]

        # 3. Compute shared consensual update (Mean Delta)
        mean_delta = {}
        for key in keys:
            mean_delta[key] = sum(w * d[key] for w, d in zip(weights, deltas))

        # 4. Extract private residuals: delta_k = Delta_k - mean_delta
        # In this centered space, \sum_k delta_k = 0, mathematically ensuring negative inner products.
        residuals = []
        for d in deltas:
            res = {key: d[key] - mean_delta[key] for key in keys}
            residuals.append(res)

        # 5. Compute before-projection cosine similarities on residuals
        flat_residuals = [self._flatten_to_vector(r) for r in residuals]
        before_cosines = []
        conflict_pairs = []
        for i in range(K):
            for j in range(i + 1, K):
                norm_i = torch.norm(flat_residuals[i])
                norm_j = torch.norm(flat_residuals[j])
                cos = torch.dot(flat_residuals[i], flat_residuals[j]) / (norm_i * norm_j + self.epsilon)
                cos_val = float(cos.item())
                before_cosines.append({"i": i, "j": j, "cosine": cos_val})
                if cos_val < 0:
                    conflict_pairs.append((i, j))

        # 6. Resolve conflicts via orthogonal projection
        corrected_residuals = self.resolve_conflicts(residuals, conflict_pairs)

        # 7. Compute after-projection cosine similarities on corrected residuals
        flat_corrected = [self._flatten_to_vector(r) for r in corrected_residuals]
        after_cosines = []
        after_conflicts = 0
        for i in range(K):
            for j in range(i + 1, K):
                norm_i = torch.norm(flat_corrected[i])
                norm_j = torch.norm(flat_corrected[j])
                cos = torch.dot(flat_corrected[i], flat_corrected[j]) / (norm_i * norm_j + self.epsilon)
                cos_val = float(cos.item())
                after_cosines.append({"i": i, "j": j, "cosine": cos_val})
                if cos_val < -1e-6:
                    after_conflicts += 1

        # 8. Aggregate: phi_new = phi_global + mean_delta + weighted_sum(corrected_residuals)
        new_global_params = {}
        for key in keys:
            res_delta = sum(w * cr[key] for w, cr in zip(weights, corrected_residuals))
            new_global_params[key] = global_params[key].to(self.device) + mean_delta[key] + self.residual_weight * res_delta

        diagnostics = {
            "num_clients": K,
            "weights": weights,
            "before_conflicts": len(conflict_pairs),
            "after_conflicts": after_conflicts,
            "before_cosines": before_cosines,
            "after_cosines": after_cosines,
            "upload_norms": [float(f.norm().item()) for f in flat_residuals],
            "is_residual_capa": True,
        }

        return new_global_params, diagnostics


if __name__ == "__main__":
    g = {"w": torch.zeros(10)}
    c = [
        {"w": torch.tensor([1.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])},
        {"w": torch.tensor([1.0, 1.0, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])},
    ]
    agg = ResidualConflictAwareAggregator()
    new_g, diag = agg.aggregate(c, g)
    print("Diagnostics:", diag)
    print("New global:", new_g["w"][:4].tolist())
