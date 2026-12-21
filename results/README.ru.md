# Результаты обучения на FMA

[English](README.md) · **Русский** · [О проекте](../README.ru.md)

В [разбиении по исполнителям](artist_split.json) 16 574 трека для обучения, 600 для валидации и 1 200 для тестирования. Все три сети оценивались на одних и тех же треках. Ссылки в столбцах с долей верных ответов ведут к предсказаниям по каждому треку.

| Модель и метрики | Лучшая эпоха | Валидация | Тест | Macro F1 на тесте |
| --- | ---: | ---: | ---: | ---: |
| [Основная CNN](cnn/summary.json) | 41 | [60,67%](cnn/valid_predictions.csv) | [56,08%](cnn/test_predictions.csv) | 55,11% |
| [Облегчённая CNN](light_cnn/summary.json) | 15 | [59,50%](light_cnn/valid_predictions.csv) | [56,58%](light_cnn/test_predictions.csv) | 56,83% |
| [MLP](mlp/summary.json) | 9 | [65,83%](mlp/valid_predictions.csv) | [59,08%](mlp/test_predictions.csv) | 59,35% |
| [Ансамбль](ensemble/summary.json) | — | [70,17%](ensemble/valid_predictions.csv) | [63,75%](ensemble/test_predictions.csv) | 64,14% |

При выборе эпохи учитывались доля верных ответов, средняя и минимальная полнота по жанрам на валидационной выборке. Для облегчённой CNN в поле `history` сохранились метрики всех 18 эпох. Для основной CNN и MLP доступны показатели лучших эпох.

## Матрица ошибок ансамбля

Строки соответствуют жанру по разметке FMA, столбцы — предсказанию. В каждой строке 200 треков.

| Жанр | Jazz | Classical | Hip-Hop | Metal | Country | Dubstep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Jazz | **125** | 28 | 16 | 12 | 8 | 11 |
| Classical | 45 | **120** | 9 | 6 | 4 | 16 |
| Hip-Hop | 7 | 3 | **122** | 8 | 7 | 53 |
| Metal | 17 | 9 | 26 | **126** | 8 | 14 |
| Country | 22 | 22 | 11 | 5 | **136** | 4 |
| Dubstep | 4 | 4 | 49 | 5 | 2 | **136** |

На путаницу между Hip-Hop и Dubstep приходится 102 из 435 ошибок. У тестовых треков 17790, 92741 и 92742 обнаружились совпадения спектрограмм с другими выборками. Таблица отражает исходный тест со всеми 1 200 треками.

## Проверка ансамбля без обучения

В каталогах сетей файлы `valid_logits.npy` и `test_logits.npy` содержат оценки шести жанров до softmax. Порядок строк совпадает с CSV соответствующей выборки, порядок жанров указан в `class_names`. В [параметрах ансамбля](ensemble/summary.json) сохранены веса, температуры и пороги коррекции. Последнее правило ранжирует треки внутри выборки, поэтому для воспроизведения результата нужно обработать весь тест одним набором.

После установки [зависимостей](../requirements.txt) запустите из корня репозитория следующий пример. Аудиозаписи и веса для этой проверки не требуются.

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

Ожидаемый результат — `765/1200 (63.75%)`.

## Загрузка обученных моделей

Скачайте [архив с весами и параметрами нормализации](https://github.com/widjeisi/music-genre-classification/releases/download/fma-models-v1/fma-genre-models-v1.zip) из [GitHub Releases](https://github.com/widjeisi/music-genre-classification/releases/tag/fma-models-v1). Распакуйте его в отдельную папку `weights/` в корне проекта. Внутри неё должны появиться три каталога моделей. Каждый файл `.pt` содержит словарь с ключом `model_state_dict`.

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

Для MLP расположите столбцы входной таблицы в порядке `columns` и примените `transform_features(X, *normalization)` к массиву признаков. Основная CNN принимает тензоры формы `(N, 1, 128, 384)`, облегчённая — `(N, 1, 128, 192)`. Обработка спектрограмм описана в [основной](../src/train_cnn.py) и [облегчённой](../src/train_light_cnn.py) моделях.
