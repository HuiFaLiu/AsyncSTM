from typing import Dict

import torch


class GradientClipper:
    def __init__(self, epsilon: float = 1e-8):
        self.epsilon = epsilon

    def compute_chunk_update(self, grad_matrix: torch.Tensor) -> torch.Tensor:
        if grad_matrix.dim() != 3:
            raise ValueError(
                "Expected a 3D gradient tensor [steps, dim_out, dim_in], "
                f"received {grad_matrix.shape}"
            )

        norms = torch.norm(grad_matrix, p="fro", dim=(-2, -1))  # [steps]

        mean_norm = norms.mean()

        scale = mean_norm / (norms + self.epsilon)  # [steps]
        normalized = grad_matrix * scale.unsqueeze(-1).unsqueeze(-1)

        return normalized.sum(dim=0)

    def clip_global_norm(
        self, gradients: Dict[str, torch.Tensor], max_norm: float = 1.0
    ) -> Dict[str, torch.Tensor]:
        norm_sq = torch.tensor(sum(torch.norm(g, p="fro").item() ** 2 for g in gradients.values()))
        total_norm = torch.sqrt(norm_sq).item()

        if total_norm <= max_norm:
            return gradients

        clip_coef = max_norm / (total_norm + self.epsilon)
        return {k: v * clip_coef for k, v in gradients.items()}
