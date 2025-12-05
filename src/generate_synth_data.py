import pandas as pd
import numpy as np
from ctgan.synthesizers import CTGAN   # ✅ new import

if __name__ == "__main__":
    model = CTGAN.load("../generators/ctgan_model.pkl")
    synth_df = model.sample(100000)
    np.savez_compressed("../data/synthetic_trajs.npz", data=synth_df.to_numpy())
    print("✅ Synthetic samples generated and saved.")
