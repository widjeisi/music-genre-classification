# Music Genre Classification

**English** · [Русский](README.ru.md)

Two convolutional neural networks (CNNs) and a multilayer perceptron (MLP) classify music from mel spectrograms and audio features. The project uses Python, PyTorch and six genres from the [Free Music Archive](https://github.com/mdeff/fma) (FMA) — Jazz, Classical, Hip-Hop, Metal, Country and Dubstep.

A university project by Yaroslav Bondarenko and Dana Nazarova. [Project slides (PDF, in Russian)](docs/presentation.pdf)

[Training results](results/README.md) · [Model weights and MLP normalization parameters](https://github.com/widjeisi/music-genre-classification/releases/tag/fma-models-v1) · [Load the trained models](results/README.md#loading-the-trained-models)

## Repository structure

| Path | Contents |
| --- | --- |
| [`src/config.py`](src/config.py) | Data and output paths, genre list and split settings. |
| [`src/common.py`](src/common.py) | Data loading, split validation, metric calculation and prediction export. |
| [`src/prepare_spectrograms.py`](src/prepare_spectrograms.py) | Track selection and mel spectrogram generation from MP3 files. |
| [`src/split_by_artist.py`](src/split_by_artist.py) | Artist-based split into training, validation and test sets. |
| [`src/train_cnn.py`](src/train_cnn.py) | Main CNN trained on 128 × 384 spectrograms. |
| [`src/train_light_cnn.py`](src/train_light_cnn.py) | Lightweight CNN trained on 128 × 192 crops with class balancing. |
| [`src/train_mlp.py`](src/train_mlp.py) | MLP trained on 296 features from `features.csv`. |
| [`src/build_ensemble.py`](src/build_ensemble.py) | Weight and threshold selection, prediction aggregation and ensemble evaluation. |
| [`requirements.txt`](requirements.txt) | Python dependencies and versions. |
| [`results/`](results/) | Artist split, metrics, model outputs and per-track predictions. |
| [`docs/`](docs/) | Presentation slides in Russian. |

## Method

- Each artist appears in only one split. The training set contains 16,574 tracks, the validation set 600 and the test set 1,200.
- The CNNs use mel spectrograms to track how energy in different frequency bands changes over time.
- The MLP uses numerical audio features. The training set determines the normalization parameters.
- The ensemble averages class probabilities using weights selected on the validation set. It then applies additional rules for Dubstep, Hip-Hop and Classical.

## Results

The goal was to classify at least 60% of all test tracks correctly and achieve at least 55% recall for each genre. The test set contains 200 tracks per genre.

| Model | Correct predictions | Accuracy | Lowest per-genre recall |
| --- | ---: | ---: | ---: |
| [Main CNN](results/cnn/summary.json) | 673 | 56.08% | 19.5% |
| [Lightweight CNN](results/light_cnn/summary.json) | 679 | 56.58% | 50.5% |
| [MLP](results/mlp/summary.json) | 709 | 59.08% | 43.5% |
| [**Ensemble of two CNNs and the MLP**](results/ensemble/summary.json) | **765** | **63.75%** | **60.0%** |

The ensemble classified 56 more tracks correctly than the best individual model. Country and Dubstep had the highest recall, with 136 correct predictions each. Classical had the lowest, with 120.

Three test tracks had identical mel spectrograms to tracks in other splits. Excluding them from the evaluation gives 63.66% accuracy and 59.39% minimum per-genre recall.

See the [predictions for all 1,200 test tracks](results/ensemble/test_predictions.csv) and the [confusion matrix](results/README.md#ensemble-confusion-matrix). You can [reproduce the ensemble results](results/README.md#reproducing-the-ensemble-results) from the saved logits without downloading audio or training the models.

## Setup and training

From the repository root, create a virtual environment and install the dependencies. These commands use Python 3.13 on macOS or Linux.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download `fma_metadata` and `fma_large` from the [FMA repository](https://github.com/mdeff/fma) and extract both archives into `data/`. The scripts expect the following layout.

```text
data/
├── fma_metadata/
│   ├── features.csv
│   ├── genres.csv
│   └── tracks.csv
└── fma_large/
    ├── 000/
    │   ├── 000002.mp3
    │   └── ...
    └── ...
```

If the files are elsewhere, set the metadata and audio paths in [`src/config.py`](src/config.py).

Generate the spectrograms and split the tracks by artist.

```sh
python src/prepare_spectrograms.py
python src/split_by_artist.py
```

The scripts write the spectrograms to `data/spectrograms/` and the split to `outputs/artist_split.json`.

Train the three models in any order. Once all three have finished training, build the ensemble.

```sh
python src/train_cnn.py
python src/train_light_cnn.py
python src/train_mlp.py
python src/build_ensemble.py
```

The ensemble script writes its settings and metrics to `outputs/ensemble/summary.json` and the true and predicted genres for each test track to `outputs/ensemble/test_predictions.csv`. New runs write to `outputs/` and leave the published files in `results/` unchanged.
