import os
import re
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from .lora_manager import LoraManager


class ArrowRouter:
    _LAYER_PATTERN = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")

    def __init__(
        self,
        router_temp: float = 1.0,
        input_norm_fn: str = "id",
        proto_norm_fn: str = "l2",
        layer_range: tuple = (-4, None),
    ):
        self.prototypes: Dict[str, np.ndarray] = {}

        self.router_temp = router_temp

        self.input_norm_fn = input_norm_fn

        self.proto_norm_fn = proto_norm_fn

        self.layer_range = layer_range

    @classmethod
    def _extract_layer_index(cls, key: str):
        match = cls._LAYER_PATTERN.search(key)
        return int(match.group(1)) if match else None

    @classmethod
    def _infer_total_layers(cls, lora_params: Dict[str, torch.Tensor]) -> int:
        layer_indices = [
            layer_idx
            for key in lora_params
            if "q_proj" in key and ("lora_A" in key or "lora_B" in key)
            if (layer_idx := cls._extract_layer_index(key)) is not None
        ]
        if not layer_indices:
            raise ValueError("Cannot infer transformer depth from LoRA parameter names")
        return max(layer_indices) + 1

    @staticmethod
    def _align_layer_prototypes(layer_prototypes: List[np.ndarray]) -> np.ndarray:
        """Align right-singular vector signs to the first layer before averaging."""
        ref = layer_prototypes[0]
        aligned = [
            proto if float(np.dot(proto, ref)) >= 0.0 else -proto
            for proto in layer_prototypes
        ]
        return np.mean(aligned, axis=0)

    def _extract_peft_prototype(self, lora_params: Dict[str, torch.Tensor]) -> np.ndarray:
        layer_prototypes = []

        total_layers = self._infer_total_layers(lora_params)

        start, end = self.layer_range

        if start is not None and start < 0:
            start = max(0, total_layers + start)

        if end is not None and end < 0:
            end = max(0, total_layers + end)

        for key, tensor in lora_params.items():
            if "q_proj" not in key or "lora_B" not in key:
                continue

            layer_idx = self._extract_layer_index(key)
            if layer_idx is None:
                continue

            if start is not None and layer_idx < start:
                continue

            if end is not None and layer_idx >= end:
                continue

            a_key = key.replace("lora_B", "lora_A")

            if a_key not in lora_params:
                continue

            lora_b = tensor.float()
            lora_a = lora_params[a_key].float()
            _, singular_b, vh_b = torch.linalg.svd(lora_b, full_matrices=False)
            u_a, singular_a, vh_a = torch.linalg.svd(lora_a, full_matrices=False)
            core = torch.diag(singular_b) @ vh_b @ u_a @ torch.diag(singular_a)
            _, _, vh_core = torch.linalg.svd(core, full_matrices=False)
            right_vectors = vh_a.T @ vh_core.T
            proto = right_vectors[:, 0].cpu().numpy()

            layer_prototypes.append(proto)

        if not layer_prototypes:
            raise ValueError(
                f"No valid q_proj lora_A/lora_B pairs found in layer_range={self.layer_range}"
            )

        return self._align_layer_prototypes(layer_prototypes)

        return prototype

    def compute_prototypes(self, lora_manager: LoraManager, cache_path: str = None) -> None:
        lora_ids = set(lora_manager.list_loras())

        if cache_path is not None and self.load_prototypes(cache_path):
            cached_ids = set(self.prototypes.keys())

            if cached_ids == lora_ids:
                print(f"Prototype cache hit: {len(lora_ids)} LoRAs loaded from {cache_path}")

                return

            else:
                missing = lora_ids - cached_ids

                extra = cached_ids - lora_ids

                print(f"Prototype cache mismatch: missing={missing}, extra={extra}. Recomputing...")

                self.prototypes = {}

        for lora_id in lora_manager.list_loras():
            try:
                lora = lora_manager.get_lora(lora_id)

                is_peft = any("lora_A" in k or "lora_B" in k for k in lora.keys())

                if is_peft:
                    prototype = self._extract_peft_prototype(lora)

                elif "lora_a" in lora and "lora_b" in lora:
                    lora_a = lora["lora_a"].float().view(-1, lora["lora_a"].shape[-1])

                    lora_b = lora["lora_b"].float().view(lora["lora_b"].shape[0], -1)

                    u_a, sigma_a, v_a = torch.svd(lora_a)

                    u_b, sigma_b, v_b = torch.svd(lora_b.T)

                    c = torch.diag(sigma_a) @ v_a.T @ v_b @ torch.diag(sigma_b)

                    u_c, sigma_c, v_c = torch.svd(c)

                    v_w = u_b @ v_c

                    prototype = v_w[:, 0].cpu().numpy()

                else:
                    param_tensor = lora_manager.extract_lora_params(lora_id).float()

                    if len(param_tensor.shape) == 1:
                        param_tensor = param_tensor.unsqueeze(1)

                    u, sigma, v = torch.svd(param_tensor)

                    prototype = u[:, 0].cpu().numpy()

                if self.proto_norm_fn == "l2":
                    prototype = prototype / (np.linalg.norm(prototype) + 1e-8)

                self.prototypes[lora_id] = prototype

            except Exception as e:
                print(f"Error computing prototype for {lora_id}: {str(e)}, skipping.")

        if cache_path is not None and self.prototypes:
            self.save_prototypes(cache_path)

    def get_prototypes(self) -> Dict[str, np.ndarray]:
        return self.prototypes

    def save_prototypes(self, save_path: str) -> None:
        if not self.prototypes:
            raise ValueError("No prototypes to save. Call compute_prototypes first.")

        save_data = {
            "lora_ids": list(self.prototypes.keys()),
            "prototypes": np.stack([self.prototypes[lid] for lid in self.prototypes.keys()]),
            "proto_norm_fn": self.proto_norm_fn,
        }

        np.savez(save_path, **save_data)

        print(f"Saved {len(self.prototypes)} prototypes to {save_path}")

    def load_prototypes(self, save_path: str) -> bool:
        if not os.path.exists(save_path):
            return False

        try:
            data = np.load(save_path, allow_pickle=True)

            lora_ids = data["lora_ids"].tolist()

            prototypes_arr = data["prototypes"]

            self.prototypes = {}

            for i, lora_id in enumerate(lora_ids):
                self.prototypes[lora_id] = prototypes_arr[i]

            print(f"Loaded {len(self.prototypes)} prototypes from {save_path}")

            return True

        except Exception as e:
            print(f"Failed to load prototypes from {save_path}: {e}")

            return False

    def route(
        self, prompt_embedding: torch.Tensor, cluster_labels: Dict[str, int], top_k: int = 1
    ) -> Tuple[List[str], List[float]]:
        if not self.prototypes:
            raise ValueError("Prototypes not computed yet")

        if self.input_norm_fn == "l2":
            prompt_embedding = F.normalize(prompt_embedding, p=2, dim=-1)

        similarities = {}

        prompt_np = prompt_embedding.cpu().numpy()

        for lora_id, prototype in self.prototypes.items():
            try:
                if len(prompt_np) != len(prototype):
                    print(
                        f"Warning: dimension mismatch for {lora_id} (prompt={len(prompt_np)}, proto={len(prototype)}), skipping."
                    )

                    continue

                similarity = abs(np.dot(prompt_np, prototype))

                similarities[lora_id] = similarity

            except Exception as e:
                print(f"Error computing similarity for {lora_id}: {str(e)}, skipping.")

                continue

        if not similarities:
            print("Warning: no valid similarities computed. All LoRAs were skipped.")

            return [], []

        clusters = {}

        for lora_id, label in cluster_labels.items():
            if lora_id not in similarities:
                continue

            if label not in clusters:
                clusters[label] = []

            clusters[label].append((lora_id, similarities[lora_id]))

        selected_loras = []

        raw_logits = []

        for cluster, lora_list in clusters.items():
            sorted_loras = sorted(lora_list, key=lambda x: x[1], reverse=True)

            for lora_id, similarity in sorted_loras[:top_k]:
                selected_loras.append(lora_id)

                raw_logits.append(similarity)

        if raw_logits:
            logits_tensor = torch.tensor(raw_logits, dtype=torch.float32)

            scaled_logits = logits_tensor / self.router_temp

            selected_weights = F.softmax(scaled_logits, dim=-1).tolist()

        else:
            selected_weights = []

        return selected_loras, selected_weights

    def route_from_clusters(
        self, prompt_embedding: torch.Tensor, cluster_labels: Dict[str, int], top_k: int = 1
    ) -> Tuple[List[str], List[float]]:
        return self.route(prompt_embedding, cluster_labels, top_k)

    def compute_svd(
        self, lora_a: torch.Tensor, lora_b: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lora_a = lora_a.view(-1, lora_a.shape[-1])

        lora_b = lora_b.view(lora_b.shape[0], -1)

        w = lora_a @ lora_b

        u, s, vh = torch.linalg.svd(w, full_matrices=False)

        return u, s, vh
