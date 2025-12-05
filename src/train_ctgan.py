import numpy as np
import pandas as pd
from ctgan.synthesizers import CTGAN   # ✅ new import
import os
import time
from tqdm import trange


if __name__ == "__main__":
    data_path = "../data/expert_trajs.npz"
    output_dir = "../generators"
    os.makedirs(output_dir, exist_ok=True)

    npz = np.load(data_path, allow_pickle=True)
    flat = npz["steps"]

    # Each item: (state, action, reward, next_state, done)
    rows = []
    for s, a, r, s2, done in flat:
        rows.append(np.concatenate([s, a, [r], s2, [done]]))
    df = pd.DataFrame(rows, columns=[f"f{i}" for i in range(len(rows[0]))])

    # Convert all to float32 (MPS-safe and consistent)
    df = df.astype(np.float32)

    print("Training CTGAN on expert trajectories...")
    ctgan = CTGAN(epochs=50, batch_size=128, pac=1, verbose=True)
    ctgan.fit(df)
    # ctgan = CTGAN(epochs=1, batch_size=128, pac=1)  
    # for epoch in trange(50, desc="CTGAN Training"):
    #     start = time.time()
    #     ctgan.fit(df)
    #     print(f"Finished epoch {epoch+1}/50 in {time.time()-start:.1f}s")
    # ctgan.save(os.path.join(output_dir, "ctgan_model.pkl"))
    ctgan.save(os.path.join(output_dir, "ctgan_model_50epochs.pkl"))
    print("✅ CTGAN trained and saved.")
