from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

TASK_SIMILARITY = {
    ("Clean", "Heat"): 0.8,
    ("Clean", "Cool"): 0.8,
    ("Heat", "Cool"): 0.9,
    ("Pick", "Pick2"): 0.7,
    ("Clean", "Pick"): 0.3,
    ("Look", "Pick"): 0.5,
    ("Look", "Clean"): 0.3,
    ("Look", "Heat"): 0.3,
    ("Look", "Cool"): 0.3,
    ("Look", "Pick2"): 0.4,
    ("Pick", "Heat"): 0.3,
    ("Pick", "Cool"): 0.3,
    ("Pick2", "Heat"): 0.3,
    ("Pick2", "Cool"): 0.3,
    ("Pick2", "Clean"): 0.3,
}


TASK_SIMILARITY = {tuple(sorted(k)): v for k, v in TASK_SIMILARITY.items()}


def get_task_similarity(task_type_1: str, task_type_2: str) -> float:
    key = tuple(sorted([task_type_1, task_type_2]))
    return TASK_SIMILARITY.get(key, 0.2)


class ConflictAwareAggregator:
    def __init__(
        self,
        device: torch.device = None,
        per_layer_similarity: bool = False,
        epsilon: float = 1e-8,
    ):
        self.device = device or torch.device("cpu")
        self.per_layer = per_layer_similarity
        self.epsilon = epsilon

    def compute_deltas(
        self, client_params: List[Dict[str, torch.Tensor]], global_params: Dict[str, torch.Tensor]
    ) -> List[Dict[str, torch.Tensor]]:
        deltas = []
        for params in client_params:
            delta = {}
            for key in global_params:
                if key in params:
                    delta[key] = params[key].to(self.device) - global_params[key].to(self.device)
                else:
                    delta[key] = torch.zeros_like(global_params[key], device=self.device)
            deltas.append(delta)
        return deltas

    def _compute_per_layer_similarity(
        self, delta_k: Dict[str, torch.Tensor], delta_j: Dict[str, torch.Tensor]
    ) -> float:
        similarities = []
        weights = []
        for key in delta_k:
            if key in delta_j:
                k_flat = delta_k[key].flatten().float()
                j_flat = delta_j[key].flatten().float()
                if torch.norm(k_flat) > 0 and torch.norm(j_flat) > 0:
                    cos_sim = F.cosine_similarity(k_flat, j_flat, dim=0)
                    similarities.append(cos_sim.item())
                    weights.append(delta_k[key].numel())

        if not similarities:
            return 0.0

        total_weight = sum(weights)
        weighted_sum = sum(s * w for s, w in zip(similarities, weights))
        return weighted_sum / total_weight

    def _compute_flat_similarity(
        self, delta_k: Dict[str, torch.Tensor], delta_j: Dict[str, torch.Tensor]
    ) -> float:
        if delta_k.keys() != delta_j.keys() or any(
            v.shape != delta_j[k].shape for k, v in delta_k.items()
        ):
            raise ValueError("All deltas must have matching keys and shapes")
        k_flat = self._flatten_to_vector(delta_k)
        j_flat = self._flatten_to_vector(delta_j)
        if torch.norm(k_flat) == 0 or torch.norm(j_flat) == 0:
            return 0.0
        return F.cosine_similarity(k_flat, j_flat, dim=0).item()

    def compute_cosine_similarity(
        self, delta_k: Dict[str, torch.Tensor], delta_j: Dict[str, torch.Tensor]
    ) -> float:
        if self.per_layer:
            return self._compute_per_layer_similarity(delta_k, delta_j)
        else:
            return self._compute_flat_similarity(delta_k, delta_j)

    def detect_conflicts(self, deltas: List[Dict[str, torch.Tensor]]) -> List[Tuple[int, int]]:
        conflict_pairs = []
        K = len(deltas)
        for k in range(K):
            for j in range(k + 1, K):
                rho = self.compute_cosine_similarity(deltas[k], deltas[j])
                if rho < 0:
                    conflict_pairs.append((k, j))
        return conflict_pairs

    def _flatten_to_vector(self, params: Dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([v.flatten().float() for v in (params[k] for k in sorted(params))])

    def _unflatten_from_vector(
        self, vector: torch.Tensor, template: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        result = {}
        offset = 0
        for key in sorted(template):
            tensor = template[key]
            num = tensor.numel()
            result[key] = vector[offset : offset + num].reshape(tensor.shape).to(tensor.dtype)
            offset += num
        return result

    def resolve_conflicts(
        self, deltas: List[Dict[str, torch.Tensor]], conflict_pairs: List[Tuple[int, int]]
    ) -> List[Dict[str, torch.Tensor]]:
        K = len(deltas)
        if not conflict_pairs:
            return deltas

        flat_deltas = [self._flatten_to_vector(d) for d in deltas]
        template = deltas[0]

        conflicts = {k: [] for k in range(K)}
        for k, j in conflict_pairs:
            conflicts[k].append(j)
            conflicts[j].append(k)

        corrected = [None] * K
        for k in range(K):
            correction = torch.zeros_like(flat_deltas[k])
            for j in conflicts[k]:
                dot = (flat_deltas[k] * flat_deltas[j]).sum()
                norm_j_sq = (flat_deltas[j] ** 2).sum()
                if norm_j_sq > 0:
                    projection = (dot / norm_j_sq) * flat_deltas[j]
                    correction += projection
            projected = flat_deltas[k] - correction
            original_norm = torch.norm(flat_deltas[k], p=2)
            projected_norm = torch.norm(projected, p=2)
            if projected_norm > original_norm:
                projected = projected * (original_norm / (projected_norm + self.epsilon))
            corrected[k] = projected

        return [self._unflatten_from_vector(c, template) for c in corrected]

    def aggregate(
        self,
        client_params: List[Dict[str, torch.Tensor]],
        global_params: Dict[str, torch.Tensor],
        sample_sizes: Optional[List[int]] = None,
    ) -> Tuple[Dict[str, torch.Tensor], dict]:
        if not client_params:
            return global_params, {
                "num_clients": 0,
                "num_conflicts": 0,
                "conflict_pairs": [],
                "weights": [],
            }
        if sample_sizes is not None and len(sample_sizes) != len(client_params):
            raise ValueError("sample_sizes must match the number of clients")
        if sample_sizes is not None and any(size < 0 for size in sample_sizes):
            raise ValueError("sample_sizes must be non-negative")

        deltas = self.compute_deltas(client_params, global_params)
        conflict_pairs = self.detect_conflicts(deltas)
        corrected_deltas = self.resolve_conflicts(deltas, conflict_pairs)

        if sample_sizes is None:
            weights = [1.0 / len(client_params)] * len(client_params)
        else:
            total_samples = sum(sample_sizes)
            if total_samples <= 0:
                weights = [1.0 / len(client_params)] * len(client_params)
            else:
                weights = [size / total_samples for size in sample_sizes]

        result = {}
        for key in global_params:
            weighted_delta = sum(
                weight * delta[key] for weight, delta in zip(weights, corrected_deltas)
            )
            result[key] = global_params[key].to(self.device) + weighted_delta

        stats = {
            "num_clients": len(client_params),
            "num_conflicts": len(conflict_pairs),
            "conflict_pairs": conflict_pairs,
            "weights": weights,
        }

        return result, stats

    def incremental_aggregate(
        self,
        client_params: List[Dict[str, torch.Tensor]],
        global_params: Dict[str, torch.Tensor],
        blend_ratio: float = 0.3,
        threshold: float = 0.001,
        task_types: Optional[List[str]] = None,
    ) -> Tuple[Dict[str, torch.Tensor], dict]:
        if len(client_params) == 0:
            return global_params, {"num_clients": 0, "num_conflicts": 0, "skipped": True}

        if len(client_params) == 1:
            delta = self.compute_deltas(client_params, global_params)[0]
            delta_norm = sum(torch.norm(v).item() for v in delta.values())
            if delta_norm < threshold:
                return global_params, {"num_clients": 1, "num_conflicts": 0, "skipped": True}
            result = {}
            for key in global_params:
                if key in client_params[0]:
                    result[key] = global_params[key].to(self.device) + blend_ratio * delta[key]
                else:
                    result[key] = global_params[key].to(self.device)
            return result, {"num_clients": 1, "num_conflicts": 0, "skipped": False}

        deltas = self.compute_deltas(client_params, global_params)

        any_large = False
        for delta in deltas:
            delta_norm = sum(torch.norm(v).item() for v in delta.values())
            if delta_norm > threshold:
                any_large = True
                break

        if not any_large:
            return global_params, {
                "num_clients": len(client_params),
                "num_conflicts": 0,
                "skipped": True,
            }

        conflict_pairs = self.detect_conflicts(deltas)
        corrected_deltas = self.resolve_conflicts(deltas, conflict_pairs)

        if task_types and len(task_types) == len(client_params):
            weights = []
            for i in range(len(task_types)):
                avg_sim = 0.0
                for j in range(len(task_types)):
                    if i != j:
                        avg_sim += get_task_similarity(task_types[i], task_types[j])
                avg_sim /= max(len(task_types) - 1, 1)
                weights.append(avg_sim)
            total_weight = sum(weights)
            if total_weight > 0:
                weights = [w / total_weight for w in weights]
            else:
                weights = [1.0 / len(client_params)] * len(client_params)
        else:
            weights = [1.0 / len(client_params)] * len(client_params)

        result = {}
        for key in global_params:
            weighted_delta = sum(w * d[key] for w, d in zip(weights, corrected_deltas))
            result[key] = global_params[key].to(self.device) + blend_ratio * weighted_delta

        stats = {
            "num_clients": len(client_params),
            "num_conflicts": len(conflict_pairs),
            "conflict_pairs": conflict_pairs,
            "skipped": False,
            "weights": weights,
        }

        return result, stats
