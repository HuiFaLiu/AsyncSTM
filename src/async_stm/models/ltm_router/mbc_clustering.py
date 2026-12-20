import json
from typing import Dict, List

import numpy as np
import torch
from .lora_manager import LoraManager
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import normalize


class MBClustering:
    def __init__(self, n_clusters: int = 4, random_state: int = 42):
        self.n_clusters = n_clusters
        self.random_state = random_state

        self.kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)

        self.cluster_labels: Dict[str, int] = {}

        self.cluster_centers: np.ndarray = None

        self.lora_params: Dict[str, np.ndarray] = {}

        self.svd_components: np.ndarray = None

        self.inverted_index: Dict[int, List[str]] = {}

    def fit(self, lora_manager: LoraManager) -> None:
        lora_ids = lora_manager.list_loras()

        param_vectors = []

        for lora_id in lora_ids:
            param_vector = lora_manager.extract_lora_params(lora_id)

            param_vector_np = param_vector.cpu().numpy()

            param_vectors.append(param_vector_np)

            self.lora_params[lora_id] = param_vector_np

        if not param_vectors:
            raise ValueError("No LoRA adapters found")

        param_vectors_np = np.array(param_vectors)

        n_samples, n_features = param_vectors_np.shape

        svd_dim = min(n_samples, n_features, 128)

        if n_features > svd_dim:
            U, S, Vt = np.linalg.svd(param_vectors_np, full_matrices=False)

            param_vectors_np = U[:, :svd_dim] * S[:svd_dim]

            self.svd_components = Vt[:svd_dim]

        else:
            self.svd_components = None

        param_vectors_np = normalize(param_vectors_np, norm="l2")

        effective_clusters = min(self.n_clusters, len(lora_ids))
        if effective_clusters < 1:
            raise ValueError("n_clusters must be at least 1")
        if effective_clusters != self.kmeans.n_clusters:
            self.n_clusters = effective_clusters
            self.kmeans = KMeans(n_clusters=effective_clusters, random_state=self.random_state)

        self.kmeans.fit(param_vectors_np)

        cluster_labels = self.kmeans.labels_

        self.cluster_labels = dict(zip(lora_ids, cluster_labels))

        self.cluster_centers = self.kmeans.cluster_centers_

        self.inverted_index = {}

        for lora_id, label in self.cluster_labels.items():
            if label not in self.inverted_index:
                self.inverted_index[label] = []

            self.inverted_index[label].append(lora_id)

    def export_mttl_format(self, output_file: str) -> None:
        clusters = self.get_clusters()

        mttl_dict = {}

        for cluster_id, loras in clusters.items():
            key = f"c{cluster_id}o{self.n_clusters}"

            mttl_dict[key] = loras

        with open(output_file, "w") as f:
            json.dump(mttl_dict, f, indent=4)

        print(f"Saved MBC clusters to {output_file} in mttl format.")

    def get_cluster_labels(self) -> Dict[str, int]:
        return self.cluster_labels

    def get_cluster_centers(self) -> np.ndarray:
        return self.cluster_centers

    def predict(self, lora_manager: LoraManager, lora_id: str) -> int:
        param_vector = lora_manager.extract_lora_params(lora_id)

        param_vector_np = param_vector.cpu().numpy().reshape(1, -1)

        if self.svd_components is not None:
            param_vector_np = param_vector_np @ self.svd_components.T

        param_vector_np = normalize(param_vector_np, norm="l2")

        cluster_label = self.kmeans.predict(param_vector_np)[0]

        self.cluster_labels[lora_id] = cluster_label

        self.lora_params[lora_id] = param_vector_np[0]

        return cluster_label

    def select_top_k_loras(self, prompt_embedding: torch.Tensor, k: int = 4) -> List[str]:
        if not self.lora_params:
            raise ValueError("Clustering not fitted yet")

        prompt_embedding_np = prompt_embedding.cpu().numpy()

        similarities = {}

        for lora_id, param_vector in self.lora_params.items():
            similarity = np.dot(prompt_embedding_np, param_vector)

            similarities[lora_id] = similarity

        sorted_loras = sorted(similarities.items(), key=lambda x: x[1], reverse=True)

        top_k_loras = [lora_id for lora_id, _ in sorted_loras[:k]]

        return top_k_loras

    def evaluate_clustering(self) -> Dict[str, float]:
        if not self.lora_params:
            raise ValueError("Clustering not fitted yet")

        lora_ids = list(self.lora_params.keys())

        param_vectors = np.array([self.lora_params[lora_id] for lora_id in lora_ids])

        cluster_labels = np.array([self.cluster_labels[lora_id] for lora_id in lora_ids])

        metrics = {
            "silhouette_score": silhouette_score(param_vectors, cluster_labels),
            "davies_bouldin_score": davies_bouldin_score(param_vectors, cluster_labels),
        }

        return metrics

    def get_loras_in_cluster(self, cluster_label: int) -> List[str]:
        return [lora_id for lora_id, label in self.cluster_labels.items() if label == cluster_label]

    def get_loras_in_cluster_fast(self, cluster_label: int) -> List[str]:
        return self.inverted_index.get(cluster_label, [])

    def get_clusters(self) -> Dict[int, List[str]]:
        clusters = {}

        for lora_id, label in self.cluster_labels.items():
            if label not in clusters:
                clusters[label] = []

            clusters[label].append(lora_id)

        return clusters
