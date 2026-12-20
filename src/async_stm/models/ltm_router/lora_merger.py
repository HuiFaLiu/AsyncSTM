from __future__ import annotations

from typing import Dict, List

import torch
from .lora_manager import LoraManager


class LoraMerger:
    def __init__(self):
        pass

    @staticmethod
    def _validate_selection(selected_loras: List[str], weights: List[float]) -> None:
        if len(selected_loras) != len(weights):
            raise ValueError("selected_loras and weights must have the same length")
        if not all(torch.isfinite(torch.tensor(weight)) for weight in weights):
            raise ValueError("LoRA fusion weights must be finite")

    @staticmethod
    def _compress_weighted_products(
        left_factors: List[torch.Tensor],
        right_factors: List[torch.Tensor],
        weights: List[float],
        target_rank: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not left_factors or not right_factors:
            raise ValueError("At least one LoRA factor pair is required")
        if len(left_factors) != len(right_factors) or len(left_factors) != len(weights):
            raise ValueError("LoRA factors and weights must have the same length")

        left_shape = left_factors[0].shape
        right_shape = right_factors[0].shape
        for left, right in zip(left_factors, right_factors):
            if left.ndim != 2 or right.ndim != 2:
                raise ValueError("LoRA factors must be matrices")
            if left.shape[1] != right.shape[0]:
                raise ValueError("LoRA factor dimensions are incompatible")
            if left.shape[0] != left_shape[0] or right.shape[1] != right_shape[1]:
                raise ValueError("Selected LoRA adapters target different layer shapes")

        weighted_left = [
            left.detach().to(device="cpu", dtype=torch.float32) * float(weight)
            for left, weight in zip(left_factors, weights)
        ]
        right = [
            factor.detach().to(device="cpu", dtype=torch.float32) for factor in right_factors
        ]
        left_cat = torch.cat(weighted_left, dim=1)
        right_cat = torch.cat(right, dim=0)

        q_left, r_left = torch.linalg.qr(left_cat, mode="reduced")
        q_right, r_right = torch.linalg.qr(right_cat.T, mode="reduced")
        core = r_left @ r_right.T
        u_core, singular_values, vh_core = torch.linalg.svd(core, full_matrices=False)

        retained_rank = min(target_rank, singular_values.numel())
        scales = singular_values[:retained_rank].clamp_min(0).sqrt()
        fused_left = (q_left @ u_core[:, :retained_rank]) * scales.unsqueeze(0)
        fused_right = scales.unsqueeze(1) * (vh_core[:retained_rank] @ q_right.T)

        if retained_rank < target_rank:
            fused_left = torch.nn.functional.pad(
                fused_left, (0, target_rank - retained_rank)
            )
            fused_right = torch.nn.functional.pad(
                fused_right, (0, 0, 0, target_rank - retained_rank)
            )

        return fused_left, fused_right

    def _fuse_peft_pair(
        self,
        loras: List[Dict[str, torch.Tensor]],
        a_key: str,
        b_key: str,
        weights: List[float],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        a_factors = []
        b_factors = []
        for lora in loras:
            if a_key not in lora or b_key not in lora:
                raise ValueError(f"Missing LoRA pair: {a_key}, {b_key}")
            a_factors.append(lora[a_key])
            b_factors.append(lora[b_key])

        reference_a = a_factors[0]
        reference_b = b_factors[0]
        if reference_a.ndim != 2 or reference_b.ndim != 2:
            raise ValueError("PEFT LoRA factors must be matrices")
        target_rank = reference_a.shape[0]
        if reference_b.shape[1] != target_rank:
            raise ValueError(f"Incompatible PEFT LoRA pair: {a_key}, {b_key}")

        fused_b, fused_a = self._compress_weighted_products(
            b_factors,
            a_factors,
            weights,
            target_rank,
        )
        return fused_a, fused_b

    def _fuse_simple_pair(
        self,
        loras: List[Dict[str, torch.Tensor]],
        weights: List[float],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        a_factors = [lora["lora_a"] for lora in loras]
        b_factors = [lora["lora_b"] for lora in loras]
        target_rank = a_factors[0].shape[1]
        if b_factors[0].shape[0] != target_rank:
            raise ValueError("Incompatible lora_a and lora_b dimensions")

        return self._compress_weighted_products(
            a_factors,
            b_factors,
            weights,
            target_rank,
        )

    def output_based_merging(
        self,
        hidden_states: torch.Tensor,
        lora_manager: LoraManager,
        selected_loras: List[str],
        weights: List[float],
    ) -> torch.Tensor:
        merged_output = torch.zeros_like(hidden_states)

        for lora_id, weight in zip(selected_loras, weights):
            lora = lora_manager.get_lora(lora_id)

            if "lora_a" in lora and "lora_b" in lora:
                projected = hidden_states @ lora["lora_a"] @ lora["lora_b"]

                merged_output += projected * weight

            else:
                raise NotImplementedError(
                    "output_based_merging does not support complex PEFT format for "
                    f"{lora_id}. Use parameter_based_fusion instead."
                )

        return merged_output

    def parameter_based_fusion(
        self, lora_manager: LoraManager, selected_loras: List[str], weights: List[float]
    ) -> Dict[str, torch.Tensor]:
        self._validate_selection(selected_loras, weights)
        if not selected_loras:
            return {}

        loras = [lora_manager.get_lora(lora_id) for lora_id in selected_loras]
        reference = loras[0]
        fused_lora: Dict[str, torch.Tensor] = {}
        handled_keys = set()

        if "lora_a" in reference or "lora_b" in reference:
            if "lora_a" not in reference or "lora_b" not in reference:
                raise ValueError("Simple LoRA state must contain lora_a and lora_b")
            if any("lora_a" not in lora or "lora_b" not in lora for lora in loras):
                raise ValueError("Selected adapters use incompatible LoRA formats")
            fused_a, fused_b = self._fuse_simple_pair(loras, weights)
            fused_lora["lora_a"] = fused_a
            fused_lora["lora_b"] = fused_b
            handled_keys.update({"lora_a", "lora_b"})

        for a_key in reference:
            if "lora_A" not in a_key:
                continue
            b_key = a_key.replace("lora_A", "lora_B", 1)
            if b_key not in reference:
                raise ValueError(f"Missing LoRA B factor for {a_key}")
            fused_a, fused_b = self._fuse_peft_pair(loras, a_key, b_key, weights)
            fused_lora[a_key] = fused_a
            fused_lora[b_key] = fused_b
            handled_keys.update({a_key, b_key})

        for key, tensor in reference.items():
            if key in handled_keys:
                continue
            if any(key not in lora or lora[key].shape != tensor.shape for lora in loras):
                raise ValueError(f"Selected adapters have incompatible parameter: {key}")
            fused_lora[key] = sum(
                lora[key].detach().to(device="cpu", dtype=torch.float32) * float(weight)
                for lora, weight in zip(loras, weights)
            )

        return fused_lora

    def ties_merging(
        self, lora_manager: LoraManager, selected_loras: List[str], top_k: float = 0.2
    ) -> Dict[str, torch.Tensor]:
        if not selected_loras:
            raise ValueError("No LoRA adapters selected")

        first_lora = lora_manager.get_lora(selected_loras[0])

        lora_keys = first_lora.keys()

        fused_params = {}

        try:
            for key in lora_keys:
                params = []

                for lora_id in selected_loras:
                    lora = lora_manager.get_lora(lora_id)

                    params.append(lora[key].cpu().float())

                params_tensor = torch.stack(params, dim=0)

                per_lora_th = torch.quantile(params_tensor.abs(), 1 - top_k, dim=1, keepdim=True)

                mask = params_tensor.abs() >= per_lora_th

                masked_params = params_tensor * mask

                sign = masked_params.sum(dim=0, keepdim=True).sign()

                same_sign_mask = masked_params.sign() == sign

                denom = same_sign_mask.sum(dim=0).clamp(min=1.0)

                fused_param = (masked_params * same_sign_mask).sum(dim=0) / denom

                fused_params[key] = fused_param

        except Exception as e:
            print(f"Error during TIES fusion: {str(e)}")

            return {}

        return fused_params

    def weighted_linear_merge(
        self, lora_manager: LoraManager, selected_loras: List[str], weights: List[float]
    ) -> Dict[str, torch.Tensor]:
        return self.parameter_based_fusion(lora_manager, selected_loras, weights)
