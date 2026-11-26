# Класифікація відходів TrashNet: три моделі комп'ютерного зору різної складності

Навчально-дослідницький проєкт із комп'ютерного зору (CV), який демонструє поступовий перехід від класичного машинного навчання на інженерних ознаках до власної згорткової нейромережі та Transfer Learning на відкритому датасеті **TrashNet**.

---

## 1. Задача та датасет

**TrashNet** (*Gary Thung & Mindy Yang, Stanford CS229, 2016*) — класичний бенчмарк для автоматичного сортування сміття за фотографіями.

- **Обсяг:** `2 527` кольорових RGB-зображень розміром `512 × 384` (при первинному EDA зафіксовано `2 524` унікальні MD5-геші та `3` точні побайтові дублікати; усі 2 527 зразків збережено для чесної сумісності з публікаціями).
- **6 класів:** `cardboard` (Картон), `glass` (Скло), `metal` (Метал), `paper` (Папір), `plastic` (Пластик), `trash` (Інше сміття).
- **Головний виклик:** помірний розмір вибірки, сильний дисбаланс класу `trash` (~5.4% вибірки), візуальна схожість прозорого скла та пластику, а також відблиски металу й зім'ятого паперу.
- **Протокол експерименту:** усі три моделі оцінено на **єдиному фіксованому стратифікованому спліті** ([`data/splits.csv`](data/splits.csv), `SEED=42`):
  - `train`: **1 768** (70%)
  - `val`: **379** (15%)
  - `test`: **380** (15%)
- **Ключові метрики:** **Macro-F1** (рівна вага кожного класу попри дисбаланс `trash`), **Accuracy**, **Weighted-F1**, per-class F1, час навчання та час інференсу на CPU (`Intel Core i7-13620H`, 8 потоків PyTorch).

---

## 2. Три моделі зростаючої складності

| Рівень | Модель | Подання даних | Особливості навчання |
| :--- | :--- | :--- | :--- |
| **1. Проста (класичне ML)** | `RandomForestClassifier` | `420` ручних ознак: RGB/HSV-гістограми (80) + глобальні статистики (15) + сітка `2×2` (24) + HOG `64×64` (288) + Sobel (3) + LBP (10) | Підбір гіперпараметрів на `val` (`n_estimators=400`, `max_depth=24`, `min_samples_leaf=2`, `class_weight="balanced"`). |
| **2. Середня (DL з нуля)** | `ScratchCNN` (Residual CNN) | Сирі RGB `128×128`, нормалізація **тільки за `train`** (`mean=[0.672, 0.638, 0.603]`, `std=[0.203, 0.205, 0.227]`) | Stem (`3→32`, `stride=2`) + 3 залишкові блоки (`32→64→128→256`) з `1×1` projection shortcut + `ConcatPool (Avg+Max)`. Аугментації без чорних кутів (`RandomRot90`), `AdamW`, `OneCycleLR` (40 епох), `label_smoothing=0.05`. |
| **3. Складна (Transfer Learning)** | `ResNet-18` (ImageNet-1K) | RGB `192×192`, стандартна ImageNet-нормалізація | Двоетапне донавчання: **Stage 1** (3 епохи warmup класифікаційної голови `fc`, backbone заморожено) → **Stage 2** (8 епох fine-tuning `layer3`, `layer4`, `fc` із диференційованим LR та `CosineAnnealingLR`). |

---

## 3. Підсумкові результати на Test (`380` зображень)

| Модель | Val Acc | Val Macro-F1 | **Test Acc** | **Test Macro-F1** | Test Weighted-F1 | Навчання (с) | Інференс на CPU (мс/фото) | Розмір (МБ) | Параметри / Вузли |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Random Forest (420 ознак)** | 79.68% | 78.78% | **77.37%** | **76.41%** | 77.40% | 1.16 | 13.87* | 4.36 | 179 652 (вузли) |
| **2. ScratchCNN (з нуля)** | 86.54% | 85.39% | **78.95%** | **78.04%** | 78.68% | 881.63 | **2.77** | 4.65 | 1 210 918 |
| **3. ResNet-18 (Transfer Learning)** | 92.61% | 91.77% | **92.11%** | **91.65%** | 92.13% | 969.54 | 25.62 | 42.72 | 11 179 590 |

*\*Для Random Forest час інференсу включає повний цикл від сирого зображення: екстракцію 420 візуальних ознак + `predict_proba`.*

### F1-score по класах на `test`

| Модель | `cardboard` | `glass` | `metal` | `paper` | `plastic` | `trash` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 81.67% | 71.62% | 71.32% | 86.36% | 75.68% | 71.79% |
| **ScratchCNN (з нуля)** | 88.52% | 74.36% | 67.86% | 85.56% | 76.92% | 75.00% |
| **ResNet-18 (Fine-Tuned)** | **95.73%** | **91.39%** | **90.48%** | **92.74%** | **91.78%** | **87.80%** |

![Порівняння моделей](results/figures/model_comparison.png)

![F1 по класах](results/figures/per_class_f1.png)

![Матриця помилок ResNet-18](results/figures/cm_resnet.png)

---

## 4. Аналіз помилок та порівняння з науковими публікаціями

- У **32** тестових фотографіях одночасно помилилися і `Random Forest`, і `ScratchCNN`, тоді як `ResNet-18` дала правильний прогноз ([`results/figures/resnet_wins.png`](results/figures/resnet_wins.png)).
- Усього `ResNet-18` припустився **30 помилок із 380** тестових прикладів ([`results/figures/resnet_errors.png`](results/figures/resnet_errors.png)): переважно це картонні коробки зі складним друком (плутаються з `paper`), банки/етикетки зі скляним блиском і фрагменти скла чи пластику.

![Помилки ResNet-18](results/figures/resnet_errors.png)

### Порівняння з літературою

| Робота / Модель | Підхід | Test Accuracy |
| :--- | :--- | :---: |
| Yang & Thung (Stanford CS229, 2016) | SVM + SIFT (70/30 спліт) | ~63.0% |
| Yang & Thung (Stanford CS229, 2016) | Перша CNN з нуля | ~22–75% |
| Aral et al. (IEEE Big Data, 2018) | Fine-tuned DenseNet-121 / InceptionResNetV2 | 95.0% / 94.0% |
| **Наш проєкт — Random Forest** | 420 ручних ознак (колір + HOG + Sobel + LBP) | **77.37%** |
| **Наш проєкт — ScratchCNN** | Власна 4-стадійна Residual CNN (`128×128`) | **78.95%** |
| **Наш проєкт — ResNet-18** | Двоетапний Transfer Learning (`192×192`) | **92.11%** |

---

## 5. Структура проєкту

```text
trashnet-cv-project/
├── data/
│   ├── raw/                  # Завантажений і розпакований датасет (у .gitignore)
│   └── splits.csv            # Фіксований стратифікований спліт (70/15/15)
├── models/
│   ├── rf.joblib             # Навчений Random Forest
│   ├── cnn_scratch.pt        # Найкращі ваги ScratchCNN
│   └── resnet18_finetune.pt  # Найкращі ваги ResNet-18
├── notebooks/
│   ├── 01_data.ipynb             # Завантаження, перевірка MD5 та EDA
│   ├── 02_random_forest.ipynb    # Модель 1: Random Forest + важливість ознак
│   ├── 03_cnn_scratch.ipynb      # Модель 2: Residual ScratchCNN з нуля
│   ├── 04_resnet_finetune.ipynb  # Модель 3: Transfer Learning ResNet-18
│   └── 05_comparison.ipynb       # Зведення, графіки, аналіз помилок, бенчмарки
├── results/
│   ├── figures/              # 13 збережених PNG-графіків
│   ├── rf.json               # Детальні метрики та test-прогнози RF
│   ├── cnn.json              # Детальні метрики, історія та прогнози CNN
│   ├── resnet.json           # Детальні метрики, історія та прогнози ResNet-18
│   └── metrics.csv           # Зведена таблиця результатів
├── src/
│   ├── config.py             # Шляхи, класи, SEED, налаштування графіків
│   ├── data.py               # Завантаження TrashNet, спліт, Dataset, аугментації
│   ├── features.py           # Екстрактор 420 ручних візуальних ознак
│   ├── models.py             # ScratchCNN та ResNet-18
│   ├── train.py              # Навчання, оцінка, замір інференсу
│   ├── metrics.py            # Метрики, JSON-звіти, матриці помилок, криві
│   └── summary.py            # Побудова metrics.csv і порівняльних діаграм
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 6. Як відтворити проєкт з нуля

```powershell
# 1. Створити та активувати віртуальне середовище
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Встановити PyTorch (CPU) та решту залежностей
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 3. Послідовно виконати ноутбуки (або відкрити їх у Jupyter / VS Code)
$env:PYTHONUTF8="1"
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_data.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/02_random_forest.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/03_cnn_scratch.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/04_resnet_finetune.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/05_comparison.ipynb
```
