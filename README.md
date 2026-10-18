# Barploty z zapisanych wyników

```bash
PYTHONPATH=src .venv/bin/python -m lista2.summary_barplots path/to/summary.csv
```

Skrypt zapisuje trzy PNG (F-score, precision, recall) w `barplots/<timestamp>/`
obok pliku wejściowego. Pokazuje końcowe wartości, etykiety liczbowe oraz
zawężoną oś Y dopasowaną do danych. Nie powtarza uczenia ani nie zmienia CSV.

Opcje: `--full-scale` ustawia oś Y od zera, `--exclude-baseline` pomija wspólny
baseline, a `--output-dir DIR` zmienia katalog główny zapisu wykresów.
