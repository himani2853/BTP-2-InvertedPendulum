import numpy as np
import os
from itertools import chain

def load_npz(file):
    return list(np.load(file, allow_pickle=True)["steps"])

def combine_datasets(dataset_files, weights, save_path):
    assert len(dataset_files) == len(weights)
    weights = np.array(weights) / np.sum(weights)

    # Load all data
    datasets = [load_npz(f) for f in dataset_files]
    counts = [len(d) for d in datasets]
    print("Loaded datasets:")
    for f,c in zip(dataset_files, counts):
        print(f"  {os.path.basename(f)} → {c:,} steps")

    # Sample according to weights
    combined = []
    for data, w in zip(datasets, weights):
        n = int(len(data) * w)
        subset = np.random.choice(len(data), n, replace=False)
        combined.extend([data[i] for i in subset])

    np.savez_compressed(save_path, steps=np.array(combined, dtype=object))
    print(f"✅ Saved combined dataset: {save_path} ({len(combined):,} transitions)")

if __name__ == "__main__":
    # Configuration
    dataset_files = [
        "../data/expert_trajs_400k.npz",
        "../data/expert_trajs_500k.npz",
        "../data/diverse_trajs/trajs_noise05.npz",
        "../data/diverse_trajs/trajs_noise10.npz",
        "../data/expert_trajs_100k.npz"
    ]
    weights = [0.3, 0.3, 0.2, 0.1, 0.1]
    combine_datasets(dataset_files, weights, "../data/combined_diverse_dataset.npz")
