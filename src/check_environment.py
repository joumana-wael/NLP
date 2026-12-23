"""Run a small, offline dependency and LSTM smoke check."""

import importlib.metadata
import json
import platform
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def main():
    matplotlib.use("Agg")
    torch.manual_seed(42)
    inputs = torch.randn(2, 5, 8)
    model = torch.nn.LSTM(input_size=8, hidden_size=4, batch_first=True)
    output, _ = model(inputs)
    output.square().mean().backward()
    assert output.shape == (2, 5, 4)
    assert all(parameter.grad is not None for parameter in model.parameters())
    vectorizer = TfidfVectorizer()
    features = vectorizer.fit_transform(["football team", "sports team", "business profit", "market profit"])
    classifier = LogisticRegression().fit(features, [0, 0, 1, 1])
    assert classifier.predict(vectorizer.transform(["football team"])).shape == (1,)
    table = pa.Table.from_pandas(pd.DataFrame({"value": np.arange(3)}))
    assert table.num_rows == 3
    packages = ["numpy", "pandas", "pyarrow", "scikit-learn", "matplotlib", "pytest", "ipykernel", "torch"]
    report = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in packages},
        "cuda_available": torch.cuda.is_available(),
        "xpu_available": hasattr(torch, "xpu") and torch.xpu.is_available(),
        "checks": "LSTM forward/backward, TF-IDF/classifier, NumPy/pandas/Arrow: passed",
    }
    destination = Path(__file__).resolve().parents[1] / "reports/environment.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
