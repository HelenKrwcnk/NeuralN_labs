<div align="center">

# 🧠 NeuralN Labs

### От одного нейрона, посчитанного вручную, до GAN и компьютерного зрения в реальном времени

<p>
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/TensorFlow%20%2F%20Keras-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/MediaPipe-0097A7?logo=google&logoColor=white" alt="MediaPipe">
  <img src="https://img.shields.io/badge/dlib-008000" alt="dlib">
  <img src="https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white" alt="Jupyter">
</p>

**11 ноутбуков · 3 скрипта · 7 датасетов · 1 путь от `sigmoid(x)` до генеративных моделей**

[Карта курса](#-карта-курса) ·
[Результаты](#-ключевые-результаты) ·
[Лабораторные](#-лабораторные-работы) ·
[Запуск](#-как-запустить) ·
[Навыки](#-что-освоено)

</div>

---

## 🗺 Карта курса

Каждая лабораторная опирается на предыдущую: сначала градиенты считаются руками, потом то же самое делает фреймворк, потом фреймворк учит сети, которые видят, читают и рисуют.

```mermaid
flowchart LR
    A["🔢 Lab 1<br/>Backprop вручную"] --> B["🧮 Lab 2<br/>NumPy-сети"]
    B --> C["📊 Lab 3<br/>MLP на Keras"]
    C --> D["🖼 Lab 3.11<br/>Свёрточные сети"]
    D --> E["🚀 Lab 4<br/>Transfer learning<br/>LSTM · dlib"]
    E --> F["🎨 GAN<br/>PyTorch"]
    E --> G["🎥 Face Detection<br/>MediaPipe + OpenCV"]

    style A fill:#fde68a,stroke:#b45309,color:#000
    style B fill:#fed7aa,stroke:#c2410c,color:#000
    style C fill:#bfdbfe,stroke:#1d4ed8,color:#000
    style D fill:#c7d2fe,stroke:#4338ca,color:#000
    style E fill:#ddd6fe,stroke:#6d28d9,color:#000
    style F fill:#fbcfe8,stroke:#be185d,color:#000
    style G fill:#bbf7d0,stroke:#15803d,color:#000
```

---

## 🏆 Ключевые результаты

| Задача | Модель | Датасет | Результат |
|---|---|---|:---:|
| XOR | 2‑3‑1, tanh, своя реализация | 4 примера | **MSE 0.00087** |
| Курс валюты на день вперёд | 1 нейрон, NumPy | реальные котировки, 2026 | **2.9090** при реальном 2.9068 |
| Распознавание кириллицы | 56‑16‑N, NumPy | битмапы 7×8 | **96.6 %** |
| Детектор спама | NumPy | собственная выборка | **100 %** |
| Рукописные цифры | MLP 500‑700‑10 | MNIST | **97.76 %** |
| Объекты на фото | CNN, 4 conv‑слоя | CIFAR‑10 | **76.94 %** |
| Кошки или собаки | VGG16 + своя голова | Dogs vs Cats, 25 000 фото | **89.1 %** val после 1 эпохи |
| Тональность отзывов | Embedding + LSTM | IMDB | **83.36 %** |
| Сравнение лиц | ResNet‑дескрипторы dlib | свои фото | 0.44 «тот же» / 0.83 «другой» |
| Генерация изображений | GAN (MLP + BatchNorm) | MNIST, Fashion‑MNIST | 50 и 80 эпох |

---

## 📚 Лабораторные работы

> 💡 Нажмите на заголовок, чтобы раскрыть подробности.

<details>
<summary><b>🔢 Lab 1 — Обратное распространение ошибки вручную</b> · <code>lab1/</code></summary>
<br>

Сеть 2‑2‑1 без фреймворков: каждый вес, дельта и шаг обновления выписаны отдельной переменной.

```mermaid
flowchart LR
    I1((I1)) -- W1 --> H1((H1))
    I1 -- W2 --> H2((H2))
    I2((I2)) -- W3 --> H1
    I2 -- W4 --> H2
    H1 -- W5 --> O((O1))
    H2 -- W6 --> O
```

**Что сделано**

1. Прямой проход и одна итерация backprop по формулам: MSE снизилась с `0.4350` до `0.4296`.
2. Обучение на **XOR** за 1000 эпох. Однослойный перцептрон застревает на MSE ≈ 0.25, что наглядно показывает, почему XOR нелинейно разделим.
3. Добавлен третий скрытый нейрон, `tanh` и функция ошибки `arctan`: **MSE 0.00087**.
4. Нейроны смещения (bias) во всех конфигурациях.

| Конфигурация | Итоговая ошибка |
|---|:---:|
| 2‑1 (без скрытого слоя) | 0.2516 |
| 2‑2‑1, sigmoid | 0.2478 |
| 2‑2‑1, sigmoid + bias | 0.1427 |
| **2‑3‑1, tanh + arctan** | **0.0009** |

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HelenKrwcnk/NeuralN_labs/blob/main/lab1/lab1.ipynb)

</details>

<details>
<summary><b>🧮 Lab 2 — Нейросети на NumPy: прогноз, классификация, распознавание</b> · <code>lab2/</code></summary>
<br>

#### 2.1 Векторизованный backprop
Тот же XOR, но через матричные операции. Сравнение архитектур 3‑5‑1 и 3‑5‑4‑1:

```
Вход [0 0] → 0.0025    Вход [0 1] → 0.9978
Вход [1 0] → 0.9977    Вход [1 1] → 0.0021
```

#### 2.2 Прогноз курса и классификация транспорта
- **Временной ряд.** По 4 предыдущим дням курса из реального Excel‑файла (`2026_month_ru.xls`) сеть предсказывает следующий. Min‑max нормализация, прогноз **2.9090** при реальном значении **2.9068**.
- **Классификатор транспорта** (4‑8‑3): по массе, мощности, вместимости и грузоподъёмности определяет *легковой / пассажирский / грузовой*. На незнакомых объектах сеть верно отнесла БелАЗ и БТР к грузовым, трамвай к пассажирским.
- **«Игровой ИИ»** (3‑8‑4): по здоровью, наличию оружия и числу врагов выбирает *атаковать / бежать / прятаться / ничего*.

#### 2.3 Распознавание символов и спам‑фильтр
Буквы русского алфавита закодированы битмапами 7×8:

```
А                Ж
░░██░░░          ██░█░██
░░██░░░          ░█░█░█░
░█░░█░░          ░█░█░█░
█░░░░█░          ░░███░░
██████░          ░░███░░
█░░░░█░          ░█░█░█░
█░░░░█░          ░█░█░█░
█░░░░█░          ██░█░██
```

- 56 входов → 16 скрытых → N классов. Обучение на одном начертании алфавита, проверка на втором: **точность 96.6 %**.
- Мини‑сеть для букв X, Y, I, L на сетке 3×3 и проверка на шум: инвертированный пиксель не сбивает распознавание (уверенность > 97 %).
- Спам‑детектор по признакам (капс, ключевые слова) — **100 %** на тестовой выборке.

[![2.1](https://img.shields.io/badge/Colab-2.1-F9AB00?logo=googlecolab)](https://colab.research.google.com/github/HelenKrwcnk/NeuralN_labs/blob/main/lab2/lab2.1.ipynb)
[![2.2](https://img.shields.io/badge/Colab-2.2-F9AB00?logo=googlecolab)](https://colab.research.google.com/github/HelenKrwcnk/NeuralN_labs/blob/main/lab2/lab2.2.ipynb)
[![2.3](https://img.shields.io/badge/Colab-2.3-F9AB00?logo=googlecolab)](https://colab.research.google.com/github/HelenKrwcnk/NeuralN_labs/blob/main/lab2/lab2.3.ipynb)

</details>

<details>
<summary><b>📊 Lab 3 — Многослойный перцептрон на MNIST</b> · <code>lab3/</code></summary>
<br>

Полносвязная сеть на Keras и серия экспериментов с гиперпараметрами. Каждый эксперимент фиксирует лучшее значение предыдущего.

**Размер мини‑выборки** (100 эпох)

```mermaid
xychart-beta
    title "Точность на тесте, %"
    x-axis "batch size" [50, 100, 200, 400]
    y-axis 94 --> 98.5
    bar [97.91, 97.36, 96.39, 94.94]
```

**Количество эпох**

```mermaid
xychart-beta
    title "Точность на тесте, %"
    x-axis "эпохи" [50, 75, 100, 125]
    y-axis 94 --> 97
    line [94.92, 95.67, 96.31, 96.58]
```

| Эксперимент | Варианты | Лучший |
|---|---|:---:|
| Нейронов во входном слое | 500 · 700 · 900 · 1200 | 97.32–97.51 % |
| Второй скрытый слой | 500 · 700 · 900 · 1200 | **700 → 97.87 %** |

**Итоговая модель** `784 → 500 → 700 → 10`: **97.76 %**. Модель сохранена (`mnist_model.json` + `.h5`) и распознаёт цифру с собственной фотографии (уверенность 98 %).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HelenKrwcnk/NeuralN_labs/blob/main/lab3/lab3.1.ipynb)

</details>

<details>
<summary><b>🖼 Lab 3.11 — Свёрточные сети: MNIST и CIFAR‑10</b> · <code>lab3.11/</code></summary>
<br>

```mermaid
flowchart LR
    IN["32×32×3"] --> C1["Conv 32 ×2"] --> P1["MaxPool<br/>Dropout .25"]
    P1 --> C2["Conv 64 ×2"] --> P2["MaxPool<br/>Dropout .25"]
    P2 --> FC["Dense 512<br/>Dropout .5"] --> OUT["Softmax 10"]
```

**Эксперименты на CIFAR‑10** (SGD + Nesterov momentum):

| Что меняли | Результат |
|---|---|
| learning rate 0.1 | 10.00 % — сеть не обучается |
| **learning rate 0.01** | **75.52 %** |
| 30 эпох вместо 25 | **76.94 %** |
| Убран второй свёрточный каскад | 67.26 % (**−9.7 п.п.**) |

Обученная модель классифицирует картинку из интернета (`plane-png-image.png`) по 10 классам CIFAR.

[![3.11](https://img.shields.io/badge/Colab-CIFAR--10-F9AB00?logo=googlecolab)](https://colab.research.google.com/github/HelenKrwcnk/NeuralN_labs/blob/main/lab3.11/3.11.ipynb)
[![MNIST](https://img.shields.io/badge/Colab-MNIST%20CNN-F9AB00?logo=googlecolab)](https://colab.research.google.com/github/HelenKrwcnk/NeuralN_labs/blob/main/lab3.11/mnist311.ipynb)

</details>

<details>
<summary><b>🚀 Lab 4 — Transfer learning, LSTM и распознавание лиц</b> · <code>lab4/</code></summary>
<br>

#### 🐱 Готовые модели ImageNet: VGG16 и ResNet50

<table>
<tr>
<td align="center"><img src="lab4/img/main1.jpg" width="180"><br><sub><b>VGG16:</b> Persian cat — 99.4 %</sub></td>
<td align="center"><img src="lab4/img/main2.jpg" width="180"><br><sub><b>ResNet50:</b> Pekinese — 96.5 %</sub></td>
</tr>
</table>

#### 🐶 Dogs vs Cats
VGG16 без верхних слоёв + `GlobalAveragePooling` + `Dense 1024` + softmax. Датасет из 25 000 фото разбит скриптом на train/validation 80/20. Уже после первой эпохи **val accuracy 89.1 %**. Обучение в Google Colab с сохранением модели на Drive.

#### 🎬 Тональность отзывов IMDB
`Embedding(5000, 32) → Dropout → LSTM(100) → Sigmoid`, отзывы обрезаны до 80 слов.
Точность **83.36 %**, подбор числа эпох (5 / 7 / 10 / 15), функция `predict_review()` для оценки произвольного текста.

#### 👤 Сравнение лиц (dlib)
68 ключевых точек лица + 128‑мерный дескриптор ResNet. Евклидово расстояние между дескрипторами:

```
фото 1 ↔ фото 2   0.44   ✅ один человек   (порог ≈ 0.6)
фото 1 ↔ фото 3   0.83   ❌ разные люди
```

[![VGG16](https://img.shields.io/badge/Colab-VGG16-F9AB00?logo=googlecolab)](https://colab.research.google.com/github/HelenKrwcnk/NeuralN_labs/blob/main/lab4/VGG16.ipynb)
[![Dogs](https://img.shields.io/badge/Colab-Dogs%20vs%20Cats-F9AB00?logo=googlecolab)](https://colab.research.google.com/github/HelenKrwcnk/NeuralN_labs/blob/main/lab4/dogs_vs_cats.ipynb)
[![LSTM](https://img.shields.io/badge/Colab-LSTM%20IMDB-F9AB00?logo=googlecolab)](https://colab.research.google.com/github/HelenKrwcnk/NeuralN_labs/blob/main/lab4/LSTM_movieReview.ipynb)
[![Face](https://img.shields.io/badge/Colab-Face%20Recognition-F9AB00?logo=googlecolab)](https://colab.research.google.com/github/HelenKrwcnk/NeuralN_labs/blob/main/lab4/face_recognt.ipynb)

</details>

<details>
<summary><b>🎨 GAN — Генерация цифр и одежды на PyTorch</b> · <code>GAN/</code></summary>
<br>

```mermaid
flowchart LR
    Z["Шум z<br/>100"] --> G["Генератор<br/>256 → 512 → 1024 → 784<br/>BatchNorm · LeakyReLU · Tanh"]
    G --> FAKE["Фейк 28×28"]
    REAL["Реальные<br/>изображения"] --> D
    FAKE --> D["Дискриминатор"]
    D --> R{"реальное?"}
    R -. градиент .-> G
```

| | Часть 1 | Часть 2 |
|---|---|---|
| Датасет | MNIST | Fashion‑MNIST |
| Эпохи | 50 | 80 |
| Стабилизация | LeakyReLU, BatchNorm, label smoothing (0.9), нормальная инициализация весов | то же |
| Оптимизатор | Adam, lr 2e‑4, β = (0.5, 0.999) | то же |

Скрипты строят кривые потерь G/D и сетку из 20 сгенерированных изображений рядом с реальными.

```bash
python GAN/gan_mnist_part1.py
python GAN/gan_fashion_part2.py
```

</details>

<details>
<summary><b>🎥 Face Detection — подсчёт аудитории с веб‑камеры</b> · <code>face_detectionCV/</code></summary>
<br>

Детектор лиц в реальном времени на **MediaPipe** (long‑range модель, до 5 м) и **OpenCV**:

- рамки вокруг каждого лица и счётчик `Count: N` поверх видео;
- раз в 5 секунд число людей пишется в лог с отметкой времени.

```text
22:58:55 - People: 1
22:59:00 - People: 1
22:59:10 - People: 0
22:59:20 - People: 1
```

```bash
python face_detectionCV/lab411.py   # выход — клавиша q
```

</details>

---

## ⚙️ Как запустить

```bash
git clone https://github.com/HelenKrwcnk/NeuralN_labs.git
cd NeuralN_labs
pip install numpy pandas xlrd scikit-learn matplotlib jupyter \
            tensorflow torch torchvision \
            opencv-python mediapipe dlib scikit-image
jupyter notebook
```

> [!TIP]
> Самый быстрый способ — кнопки **Open in Colab** внутри каждой лабораторной: ничего не нужно устанавливать.

> [!NOTE]
> `lab3/lab3.1.ipynb` написан под старый Keras с бэкендом Theano. `dogs_vs_cats.ipynb` ожидает датасет на Google Drive. `face_recognt.ipynb` сам скачивает модели dlib.

---

## 🧩 Что освоено

<table>
<tr>
<td valign="top" width="33%">

**Основы**
- прямой и обратный проход
- sigmoid, tanh, ReLU, softmax
- MSE, arctan, cross‑entropy
- bias, нормализация данных
- one‑hot кодирование

</td>
<td valign="top" width="33%">

**Архитектуры**
- MLP
- CNN (Conv, Pooling, Dropout)
- RNN / LSTM + Embedding
- GAN
- VGG16, ResNet50

</td>
<td valign="top" width="33%">

**Практика**
- подбор гиперпараметров
- transfer learning
- сохранение и загрузка моделей
- инференс на своих данных
- CV в реальном времени

</td>
</tr>
</table>

---

## 📁 Структура

```
NeuralN_labs/
├── lab1/              # backprop вручную, XOR, tanh, bias
├── lab2/              # NumPy-сети: прогноз курса, классификаторы, буквы, спам
├── lab3/              # MLP на MNIST + сохранённая модель
├── lab3.11/           # CNN: MNIST и CIFAR-10
├── lab4/              # VGG16/ResNet50, Dogs vs Cats, LSTM IMDB, dlib
├── GAN/               # GAN на PyTorch: MNIST и Fashion-MNIST
└── face_detectionCV/  # детектор лиц MediaPipe + лог аудитории
```

<div align="center">
<br>

Если репозиторий пригодился — поставьте ⭐

</div>
