# Sieci neuronowe

## Lista 3 — pojedynczy eksperyment MLP

```bash
PYTHONPATH=src .venv/bin/python -m lista3.run_test --epochs 2000
```

Sieć `d → d → 1` używa ReLU w warstwie ukrytej i wyjścia liniowego.
Strata wykorzystuje `sigmoid` i `cost` z listy 2, a przygotowanie Heart Disease
korzysta z podziału i pipeline'u listy 1 (dopasowanie tylko na treningu).
Wagi: `N(0, 0.01²)`, biasy: zero, seed: 0, learning rate: 0.01, full-batch.
Gradient straty to `sigmoid(z) - y`; dla skrajnych predykcji koszt jest obcinany
tak samo jak w liście 2, a gradient pozostaje gradientem kosztu logistycznego.

Każda warstwa przyjmuje jedną instancję aktywacji, np. `activation=Relu()`.
Próbki są kolumnami macierzy `(liczba_cech, liczba_próbek)`; `forward`
i `backward` liczą cały batch macierzowo, bez pętli po próbkach i neuronach.
Każda warstwa zachowuje cache z `forward`, więc `backward` nie powtarza
przejścia w przód. Gradienty są uśredniane raz, na wejściu do `MLP.backward`.
Instancje aktywacji muszą być osobne dla każdej warstwy ze względu na cache.

Metryki końcowe są wypisywane w konsoli. `history.csv`, `summary.csv` oraz
`plots/training_loss.png` trafiają do osobnego katalogu w `reports/lista3/`.
Zapis CSV wykorzystuje `DataFrameManager` z listy 2, a zapis wykresu jego
odziedziczoną metodę `PlotManager.save_plot` z listy 1.
Opcja `--output-dir DIR` zmienia
katalog nadrzędny wyników. Pobranie Heart Disease wymaga dostępu do UCI.
Po instalacji pakietu dostępna jest także komenda `lista3_tests`.

Organizacja modułu:

```text
lista3/
├── nn/                  # MLP, warstwa, aktywacje i funkcja kosztu
├── experiments/
│   ├── data.py          # przygotowanie Heart Disease
│   ├── run.py           # budowa modelu, trening, ewaluacja i zapis wyników
│   └── plots.py         # wykres historii uczenia
└── run_test.py          # punkt wejścia CLI
```

Klasy sieci importujemy np. przez `from lista3.nn import MLP, Layer, Relu`.

## Lista 2 — zapisane wyniki

```bash
PYTHONPATH=src .venv/bin/python -m lista2.summary_barplots path/to/summary.csv
```

Skrypt zapisuje trzy PNG (F-score, precision, recall) w `barplots/<timestamp>/`
obok pliku wejściowego. Pokazuje końcowe wartości, etykiety liczbowe oraz
zawężoną oś Y dopasowaną do danych. Nie powtarza uczenia ani nie zmienia CSV.

Opcje: `--full-scale` ustawia oś Y od zera, `--exclude-baseline` pomija wspólny
baseline, a `--output-dir DIR` zmienia katalog główny zapisu wykresów.
