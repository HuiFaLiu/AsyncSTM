import os
from typing import Any, Dict, List

import torch
from safetensors.torch import load_file


class LoraManager:
    def __init__(self, lora_dir: str = "./loras"):
        self.lora_dir = lora_dir

        self.loras: Dict[str, Dict[str, torch.Tensor]] = {}

        self.peft_models: Dict[str, Any] = {}

        os.makedirs(lora_dir, exist_ok=True)

    def load_lora(self, lora_id: str, lora_path: str) -> None:
        if os.path.isdir(lora_path):
            try:
                safetensors_path = os.path.join(lora_path, "adapter_model.safetensors")

                bin_path = os.path.join(lora_path, "adapter_model.bin")

                if os.path.exists(safetensors_path):
                    lora_params = load_file(safetensors_path, device="cpu")

                elif os.path.exists(bin_path):
                    lora_params = torch.load(bin_path, map_location="cpu", weights_only=True)

                else:
                    raise FileNotFoundError(f"Cannot find adapter weights in {lora_path}")

                self.loras[lora_id] = lora_params

                print(f"Loaded PEFT LoRA Weights (CPU ONLY): {lora_id} from {lora_path}")

            except Exception as e:
                raise ValueError(f"Failed to load PEFT LoRA weights: {str(e)}")

        else:
            lora_params = torch.load(lora_path, map_location="cpu", weights_only=True)

            lora_a = lora_params.get("lora_a", None)

            lora_b = lora_params.get("lora_b", None)

            if lora_a is None or lora_b is None:
                raise ValueError(f"Invalid LoRA file: {lora_path}")

            self.loras[lora_id] = {"lora_a": lora_a, "lora_b": lora_b}

    def save_lora(self, lora_id: str) -> None:
        if lora_id not in self.loras:
            raise ValueError(f"LoRA not found: {lora_id}")

        lora_path = os.path.join(self.lora_dir, f"{lora_id}.pt")

        torch.save(self.loras[lora_id], lora_path)

    def get_lora(self, lora_id: str) -> Dict[str, torch.Tensor]:
        if lora_id not in self.loras:
            lora_path = os.path.join(self.lora_dir, f"{lora_id}.pt")

            if os.path.exists(lora_path):
                self.load_lora(lora_id, lora_path)

            else:
                raise ValueError(f"LoRA not found: {lora_id}")

        return self.loras[lora_id]

    def list_loras(self) -> List[str]:
        return list(self.loras.keys())

    def extract_lora_params(self, lora_id: str) -> torch.Tensor:
        lora = self.get_lora(lora_id)

        if any("lora" in key.lower() for key in lora.keys()):
            lora_tensors = []

            for key, tensor in lora.items():
                if "lora" in key.lower():
                    lora_tensors.append(tensor.flatten())

            if not lora_tensors:
                for key, tensor in lora.items():
                    lora_tensors.append(tensor.flatten())

            if not lora_tensors:
                raise ValueError(f"No parameters found for {lora_id}")

            param_vector = torch.cat(lora_tensors)

        else:
            try:
                lora_a = lora["lora_a"]

                lora_b = lora["lora_b"]

                ab_product = torch.matmul(lora_a, lora_b)

                param_vector = ab_product.flatten()

            except KeyError:
                lora_tensors = []

                for key, tensor in lora.items():
                    lora_tensors.append(tensor.flatten())

                if not lora_tensors:
                    raise ValueError(f"No parameters found for {lora_id}")

                param_vector = torch.cat(lora_tensors)

        param_vector = param_vector.float()

        param_vector = param_vector / (torch.norm(param_vector) + 1e-8)

        return param_vector

    def create_dummy_lora(
        self, lora_id: str, in_features: int = 4096, out_features: int = 4096, rank: int = 8
    ) -> None:
        lora_a = torch.randn(in_features, rank)

        lora_b = torch.randn(rank, out_features)

        self.loras[lora_id] = {"lora_a": lora_a, "lora_b": lora_b}

        self.save_lora(lora_id)

    def apply_lora(self, model, lora_id: str):
        return model

    def clear(self) -> None:
        self.loras.clear()

        self.peft_models.clear()
