import sys

def check_environment():
    print("Python executable:", sys.executable)
    print("Python version:", sys.version)

    import pandas as pd
    import numpy as np
    import sklearn
    import datasets
    import transformers
    import torch
    import matplotlib
    import seaborn
    import tqdm

    print("\nInstalled libraries:")
    print("pandas:", pd.__version__)
    print("numpy:", np.__version__)
    print("scikit-learn:", sklearn.__version__)
    print("datasets:", datasets.__version__)
    print("transformers:", transformers.__version__)
    print("torch:", torch.__version__)
    print("matplotlib:", matplotlib.__version__)
    print("seaborn:", seaborn.__version__)
    print("tqdm:", tqdm.__version__)

    print("\nEnvironment check completed successfully.")


if __name__ == "__main__":
    check_environment()