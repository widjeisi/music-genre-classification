# FMA training results

**English** · [Русский](README.ru.md) · [Project overview](../README.md)

The [artist split](artist_split.json) contains 16,574 training tracks, 600 validation tracks and 1,200 test tracks. All three networks used the same splits. The accuracy figures link to the individual predictions.

| Model and metrics | Best epoch | Validation accuracy | Test accuracy | Test macro F1 |
| --- | ---: | ---: | ---: | ---: |
| [Main CNN](cnn/summary.json) | 41 | [60.67%](cnn/valid_predictions.csv) | [56.08%](cnn/test_predictions.csv) | 55.11% |
| [Lightweight CNN](light_cnn/summary.json) | 15 | [59.50%](light_cnn/valid_predictions.csv) | [56.58%](light_cnn/test_predictions.csv) | 56.83% |
| [MLP](mlp/summary.json) | 9 | [65.83%](mlp/valid_predictions.csv) | [59.08%](mlp/test_predictions.csv) | 59.35% |
| [Ensemble](ensemble/summary.json) | — | [70.17%](ensemble/valid_predictions.csv) | [63.75%](ensemble/test_predictions.csv) | 64.14% |

Epoch selection took into account validation accuracy, mean per-genre recall and minimum per-genre recall. For the lightweight CNN, `history` contains metrics for all 18 epochs. For the main CNN and MLP, the summaries report metrics for the best epoch.

## Ensemble confusion matrix

Rows show the FMA labels and columns show the predicted genres. Each row represents 200 tracks.

| Genre | Jazz | Classical | Hip-Hop | Metal | Country | Dubstep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Jazz | **125** | 28 | 16 | 12 | 8 | 11 |
| Classical | 45 | **120** | 9 | 6 | 4 | 16 |
| Hip-Hop | 7 | 3 | **122** | 8 | 7 | 53 |
| Metal | 17 | 9 | 26 | **126** | 8 | 14 |
| Country | 22 | 22 | 11 | 5 | **136** | 4 |
| Dubstep | 4 | 4 | 49 | 5 | 2 | **136** |

Confusion between Hip-Hop and Dubstep accounts for 102 of the 435 errors. Test tracks 17790, 92741 and 92742 have spectrograms that match tracks in other splits. The matrix includes all 1,200 tracks from the original test.

## Reproducing the ensemble results

Each network’s `valid_logits.npy` and `test_logits.npy` files contain the scores for all six genres before softmax. Rows follow the order in the corresponding prediction CSV. The `class_names` array gives the column order.

The [ensemble configuration](ensemble/summary.json) includes the weights, temperatures and correction thresholds. The last rule ranks tracks within a split, so process the entire test set at once to reproduce the published predictions.

Install the [dependencies](../requirements.txt) and run the following command from the repository root. This check uses the saved logits and requires no audio files or model weights.

```sh
PYTHONPATH=src python3 - <<'PY'
import json
from pathlib import Path

import numpy as np
import pandas as pd
import build_ensemble as ensemble

root = Path("results")
params = json.loads((root / "ensemble/summary.json").read_text(encoding="utf-8"))
classes = params["class_names"]
config = params["best_config"]
expected = pd.read_csv(root / "ensemble/test_predictions.csv")
folders = {
    ensemble.CNN_MEDIUM_MODEL: "cnn",
    ensemble.CNN_LIGHT_MODEL: "light_cnn",
    ensemble.MLP_MODEL: "mlp",
}
models = {}
for name, folder in folders.items():
    rows = pd.read_csv(root / folder / "test_predictions.csv")
    np.testing.assert_array_equal(rows.track_id, expected.track_id)
    np.testing.assert_array_equal(rows.y_true, expected.true_label)
    models[name] = {"test_logits": np.load(root / folder / "test_logits.npy")}

probs, parts = ensemble.make_probs_for_config(models, "test", config)
probs = ensemble.apply_dubstep_calibration(probs, parts, classes, config)
pred, _ = ensemble.apply_targeted_rescue(probs, parts, classes, params["best_rescue_params"])
np.testing.assert_array_equal(pred, expected.pred_label)
correct = (pred == expected.true_label).sum()
print(f"{correct}/{len(pred)} ({correct / len(pred):.2%})")
PY
```

Expected output is `765/1200 (63.75%)`.

## Loading the trained models

Download the [weights and normalization parameters](https://github.com/widjeisi/music-genre-classification/releases/download/fma-models-v1/fma-genre-models-v1.zip) from [GitHub Releases](https://github.com/widjeisi/music-genre-classification/releases/tag/fma-models-v1). Extract the three model directories directly into `weights/` at the repository root. Each `.pt` file contains a dictionary with a `model_state_dict` entry.

```sh
PYTHONPATH=src python3 - <<'PY'
from pathlib import Path

import numpy as np
import torch
from train_cnn import ComplexMelCNN
from train_light_cnn import FastLightCNN
from train_mlp import FeatureResidualMLPHeavy, transform_features

root = Path("weights")
models = {
    "mel_rescnn_medium": ComplexMelCNN(num_classes=6),
    "mel_rescnn_light_fast_seed7": FastLightCNN(num_classes=6),
    "feature_mlp_heavy": FeatureResidualMLPHeavy(input_dim=296, num_classes=6),
}
for name, model in models.items():
    path = root / name / f"{name}_best.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

with np.load(root / "feature_mlp_heavy/preprocessor.npz", allow_pickle=False) as data:
    columns = data["feature_cols"].tolist()
    normalization = (data["train_means"], data["mean"], data["std"])
PY
```

For the MLP, arrange the input columns in the order given by `columns` and apply `transform_features(X, *normalization)` to the feature array. The [main CNN](../src/train_cnn.py) takes tensors of shape `(N, 1, 128, 384)`. The [lightweight CNN](../src/train_light_cnn.py) takes tensors of shape `(N, 1, 128, 192)`. Both training scripts show how to preprocess the spectrograms.
