# Sieci neuronowe

## Lista 3 — eksperymenty MLP i regresji logistycznej

```bash
PYTHONPATH=src .venv/bin/python -m lista3.run_test
```

Domyślnie uruchamiamy 10 000 epok, seed `0`, learning rate `0.01`, full-batch,
wagi `N(0, 0.01²)` i zerowe biasy. Te same ustawienia dotyczą regresji
logistycznej, uruchamianej przez `run_reg_log` z listy 2.
`d` oznacza liczbę cech po preprocessingu, a `h = max(1, d // 4)`.
MLP używa ReLU w warstwach ukrytych i wyjścia liniowego.

| Grupa | Porównywane przypadki |
|---|---|
| `width` | Jedna warstwa ukryta: `h`, `d`, `4d`; dane standaryzowane |
| `normalization` | MLP `[d]` ze standaryzacją i bez |
| `depth` | 1, 2, 3, 4, 5 i 10 warstw ukrytych, każda szerokości `d`; dane standaryzowane |
| `models_normalized` | MLP `[d]` i regresja logistyczna; dane standaryzowane |
| `models_raw` | MLP `[d]` i regresja logistyczna; dane niestandaryzowane |

Obecnie w `build_test_groups()` aktywna jest tylko grupa `depth`: sześć
konfiguracji o niezmienionych ustawieniach. Pozostałe grupy są zakomentowane.
Wspólne konfiguracje aktywnych grup są trenowane raz i wykorzystywane ponownie.
Regresja pojawia się wyłącznie po włączeniu odpowiednich grup porównania modeli.

Przygotowanie danych korzysta z `split_data()` i `get_pipeline()` listy 1.
Stratyfikowany podział 80/20 (`random_state=42`) jest wykonywany raz dla całego
zestawu. `get_pipeline(standardize=False)` wyłącza tylko skalowanie cech
numerycznych; imputacja i kodowanie one-hot pozostają takie same. Oba pipeline'y
są dopasowywane wyłącznie na treningu. Domyślne `get_pipeline()` nadal skaluje
dane, więc zachowuje dotychczasowe działanie list 1 i 2.

Strata wykorzystuje `sigmoid` i `cost` z listy 2.
Gradient straty to `sigmoid(z) - y`; dla skrajnych predykcji koszt jest obcinany
tak samo jak w liście 2, a gradient pozostaje gradientem kosztu logistycznego.

Każda warstwa przyjmuje jedną instancję aktywacji, np. `activation=Relu()`.
Próbki są kolumnami macierzy `(liczba_cech, liczba_próbek)`; `forward`
i `backward` liczą cały batch macierzowo, bez pętli po próbkach i neuronach.
Każda warstwa zachowuje cache z `forward`, więc `backward` nie powtarza
przejścia w przód. Gradienty są uśredniane raz, na wejściu do `MLP.backward`.
Instancje aktywacji muszą być osobne dla każdej warstwy ze względu na cache.

### Opcjonalna inicjalizacja i optymalizacja MLP

`ExperimentConfig` przyjmuje dodatkowo:

- `initialization=InitializationConfig(method="normal", std=0.01)`:
  `method="he"` ustawia odchylenie `sqrt(2 / fan_in)` dla każdej warstwy
  ukrytej z ReLU. Liniowe wyjście zachowuje odchylenie `std`; biasy są zerowe.
- `optimizer=OptimizerConfig(method="gd", learning_rate=0.01)`:
  `method="adam"` włącza Adam z `beta1=0.9`, `beta2=0.999`, `epsilon=1e-8`.
  Współczynniki można nadpisać w konfiguracji. Learning rate nie zmienia się
  automatycznie po wybraniu Adama.
- `batch_size=None`: full-batch; `1`: jedna próbka na aktualizację;
  większa dodatnia liczba: mini-batch. Wartość co najmniej równa liczbie próbek
  oznacza efektywnie full-batch. Zwykły GD z `batch_size=1` jest SGD; Adam
  niezależnie korzysta z wybranego podziału danych.
- `shuffle=True`: tasowanie próbek na początku każdej epoki, wyłącznie przy
  batchach mniejszych od treningu. Osobny generator korzysta z seedu przebiegu
  i nie zmienia inicjalizacji wag. `shuffle=False` zachowuje kolejność próbek.

Konfiguracje importujemy przez:

```python
from lista3.experiments.config import (
    ExperimentConfig, InitializationConfig, OptimizerConfig,
)
```

Są to opcje konfiguracyjne, bez nowych flag CLI i bez nowych przypadków
eksperymentalnych. Domyślnie nadal działa normalna inicjalizacja z odchyleniem
`0.01` i full-batch GD. Nowe funkcje dotyczą wyłącznie MLP; próba ustawienia
ich dla regresji logistycznej zgłasza błąd.

Każda epoka obejmuje wszystkie próbki, również ostatni niepełny batch.
Gradient jest uśredniany przez rzeczywistą wielkość bieżącego batcha. Adam
przechowuje momenty wag i biasów pomiędzy batchami i epokami, z korekcją
obciążenia; licznik zwiększa się raz na aktualizację całego modelu. Stan jest
tworzony od nowa dla każdego przebiegu.

`MLP.step(learning_rate)` zachowuje dotychczasowy interfejs. Opcjonalnie przyjmuje
`optimizer=Adam(...)` lub `optimizer=GradientDescent()` z `lista3.nn`;
instancję Adama trzeba utworzyć raz i przekazywać w kolejnych aktualizacjach.

### Pomiary i wyniki

Strata treningowa jest zapisywana w każdej epoce, a metryki testowe w epokach
`0, 10, …, 10 000`. Końcowa epoka jest zawsze uwzględniana, również gdy budżet
nie jest wielokrotnością interwału. F1, recall i precision dotyczą klasy
`Disease` przy progu `0.5`; przy braku przewidzianych pozytywów stosujemy
`zero_division=0`. Dodatkowo zapisujemy accuracy i stratę testową.
Strata treningowa po epoce jest liczona na całym treningu przy końcowych
wagach tej epoki, a nie jako średnia strat kolejnych batchy.

Wyniki trafiają do unikalnego katalogu w `src/lista3/results/`:

```text
summary.csv                # konfiguracja, status i końcowe metryki każdego przebiegu
history.csv                # metryki w punktach kontrolnych
loss_history.csv           # strata treningowa każdej epoki
groups.csv                 # przypisanie run_id do grup
groups/<group_id>/
    summary.csv
    history.csv
    plots/                 # plansza 2×2, 4 osobne krzywe, 3 końcowe słupki
runs/<run_id>/
    summary.csv
    history.csv
    loss_history.csv
    dashboard.png          # indywidualna plansza loss/F1/recall/precision
```

Kolory przebiegów są spójne we wszystkich grupach; regresja ma linię przerywaną.
Zapis wykorzystuje `DataFrameManager` z listy 2 i odziedziczony `PlotManager`
z listy 1. Niefinitywne parametry, predykcje lub straty zatrzymują dany przebieg,
zachowując skończoną historię; inne konfiguracje nadal są wykonywane. Przebieg
nieudany ma status `failed`, opis błędu i brak końcowych metryk testowych.
`training_seconds` obejmuje trening oraz pomiary metryk, bez zapisu i wykresów.
Podsumowanie zapisuje również metodę inicjalizacji i rzeczywiste odchylenia
poszczególnych warstw (`layer_initialization_stds`), optymalizator i jego
parametry, żądany i efektywny batch size, efektywne tasowanie, liczbę
aktualizacji na epokę i wykonanych aktualizacji. Dla He pojedyncze
`initialization_std` jest puste, ponieważ warstwy mają różne odchylenia.

Opcje: `--epochs N`, `--seed N`, `--metric-interval N` i `--output-dir DIR`.
Pobranie Heart Disease wymaga dostępu do UCI. Po instalacji pakietu dostępna
jest także komenda `lista3_tests`. Dotychczasowy pojedynczy eksperyment można
wykonać przez `from lista3.run_test import run_test; run_test(epoch_count=2000)`.

Nie stosujemy early stopping ani wyboru najlepszej epoki na teście. Raportujemy
wynik po zadanym budżecie. Jeden seed i jeden podział nie określają zmienności
wyników; wolne uczenie głębokiej sieci przy małych wagach jest częścią obserwacji.

Organizacja modułu:

```text
lista3/
├── nn/                  # MLP, warstwa, aktywacje, koszt i optymalizatory
├── experiments/
│   ├── data.py          # przygotowanie Heart Disease
│   ├── config.py        # przypadki i grupy eksperymentów
│   ├── training.py      # budowa modeli, trening i wspólna ewaluacja
│   ├── run.py           # deduplikacja, uruchamianie i zapis wyników
│   └── plots.py         # wykresy grup i pojedynczych przebiegów
└── run_test.py          # punkt wejścia CLI
```

Klasy sieci importujemy np. przez `from lista3.nn import MLP, Layer, Relu`.

Testy automatyczne bez pobierania danych:

```bash
PYTHONPATH=src MPLBACKEND=Agg .venv/bin/python -m unittest discover -s tests -v
```

## Lista 2 — zapisane wyniki

```bash
PYTHONPATH=src .venv/bin/python -m lista2.summary_barplots path/to/summary.csv
```

Skrypt zapisuje trzy PNG (F-score, precision, recall) w `barplots/<timestamp>/`
obok pliku wejściowego. Pokazuje końcowe wartości, etykiety liczbowe oraz
zawężoną oś Y dopasowaną do danych. Nie powtarza uczenia ani nie zmienia CSV.

Opcje: `--full-scale` ustawia oś Y od zera, `--exclude-baseline` pomija wspólny
baseline, a `--output-dir DIR` zmienia katalog główny zapisu wykresów.
