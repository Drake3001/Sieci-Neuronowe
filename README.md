# Sieci neuronowe

## Lista 6 — przygotowanie danych imion

Polecenia poniżej przygotowują lokalne dane dla modelu przewidującego kolejne znaki.

Polecenie `export-names` zapisuje po jednym CSV na kraj w `data/names_dataset/`.
Korzysta z indeksu imion zawartego w pakiecie
[names-dataset](https://pypi.org/project/names-dataset/). Eksport obejmuje skojarzenia
imion z krajami zapisane w tym indeksie. W CSV pola nazwiska i płci są puste.
`--countries` wybiera kraje, a `--output-dir` zmienia katalog eksportu.

```bash
uv run --locked --extra names-dataset lista6 export-names --countries=PL,DE,GB,FR,ES
uv run --locked lista6 prepare --raw-dir=data/names_dataset --countries=PL,DE,GB,FR,ES
uv run lista6 inspect --data-dir=data/lista6/processed/KATALOG_URUCHOMIENIA --batch-size=64
```

Importer przegląda rekurencyjnie wszystkie pliki `.csv` w podanym katalogu.
Obsługuje również CSV z pełnego zbioru. Oczekuje UTF-8 i kolumn
`first_name,last_name,gender,country_code`, z takim nagłówkiem lub bez niego.

Domyślne kraje to Polska, Niemcy, Wielka Brytania, Francja i Hiszpania.
Każdy wybrany kraj musi mieć rekordy w dostarczonych plikach. Kody krajów
są sprawdzane względem listy obsługiwanej przez źródłowy zbiór.
Imiona są zamieniane na małe litery, pozbawiane otaczających białych znaków
i diakrytyków; dodatkowo `ł→l`, `ø→o`, `ß→ss`, `æ→ae`, `œ→oe`.
Akceptowane są wyłącznie imiona z liter `a–z`, domyślnie od 1 do 16 znaków
po normalizacji. Puste wartości, pozostałe znaki i zbyt długie imiona są
odrzucane. Imiona złożone ze spacjami lub łącznikami nie są sklejane.

Duplikaty po normalizacji są usuwane globalnie, również między krajami.
Każde unikalne imię jest jedną próbką; częstość występowania osób nie stanowi
wagi. Posortowana lista jest tasowana lokalnym generatorem z seedem `42`
i dzielona na train/validation/test: 80/10/10. Liczności train i validation
są zaokrąglane w dół, reszta trafia do testu. Pusty podział kończy import błędem.

Każde uruchomienie tworzy nowy katalog pod `data/lista6/processed/`.
`--output-dir=KATALOG` zmienia katalog nadrzędny. Zapis obejmuje
`train.txt`, `validation.txt`, `test.txt`, `vocab.json` i `manifest.json`.
Manifest zawiera konfigurację, wersję normalizacji, ścieżki i SHA-256 źródeł,
liczności podziałów, histogram długości i statystyki importu. Liczniki odrzuceń
dotyczą wybranych krajów, a `rows_read` obejmuje wszystkie rekordy danych.
`accepted_rows` liczy poprawne wystąpienia przed deduplikacją;
`duplicates_removed` liczy nadmiarowe wystąpienia globalnie.
Lokalne dane są ignorowane przez Git.

Interfejs Python dla kolejnego etapu:

```python
from lista6.data import create_loaders

loaders, manifest = create_loaders("data/lista6/processed/KATALOG_URUCHOMIENIA")
batch = next(iter(loaders["train"]))
# batch: input_ids, target_ids (torch.long), target_mask (torch.bool)
# Każdy tensor ma kształt [batch, max_name_length + 1].
```

Słownik ma 29 tokenów: `PAD=0`, `BOS=1`, `EOS=2`, litery `a–z=3–28`.
Dla `anna` wejściem jest `[BOS,a,n,n,a]`, celem `[a,n,n,a,EOS]`;
obie sekwencje są dopełniane z prawej `PAD`, domyślnie do długości 17.
`target_mask` obejmuje litery i `EOS`. Trening pomija cele `PAD` w stracie i metrykach.
Maska przyczynowa Self-Attention jest elementem modelu.
DataLoadery trzymają dane na CPU, domyślnie używają batcha 64,
`num_workers=0` i zachowują ostatni niepełny batch. Tasowany jest tylko train,
z własnym generatorem korzystającym domyślnie z seedu manifestu.
`load_datasets(data_dir)` zwraca słownik Datasetów i manifest bez tworzenia loaderów.

### Trening wariantów modelu

```bash
uv run lista6 train KATALOG_DANYCH
uv run lista6 train KATALOG_DANYCH --config=experiments/lista6/architecture.json
```

Pierwsze polecenie trenuje wariant `baseline` z wartościami domyślnymi.
Preset `architecture.json` porównuje osobno szerokość modelu (8, 16, 32 przy
dwóch warstwach) i głębokość (1, 2, 4 warstwy przy szerokości 8).
`--config` przyjmuje plik JSON ze słownikiem wariantów, np.

```json
{
  "small": {"d_model": 8, "num_layers": 2},
  "wide": {"d_model": 16, "num_layers": 2, "epochs": 20}
}
```

Ten sam słownik można przekazać bezpośrednio w Pythonie:

```python
from lista6.training import train_models

run_dir = train_models(
    {
        "small": {"d_model": 8, "num_layers": 2},
        "wide": {"d_model": 16, "num_layers": 2, "epochs": 20},
    },
    data_dir="data/lista6/processed/KATALOG_URUCHOMIENIA",
)
```

Wariant może ustawić `d_model`, `num_layers`, `epochs`, `batch_size` oraz
`learning_rate`. Domyślne wartości to odpowiednio 8, 2, 10, 64 i 0.001.
Opcjonalne `output_hidden_dim` ustawia szerokość ukrytej warstwy głowicy
`Linear → GELU → Linear`. Pominięcie pola lub `null` wybiera głowicę liniową.
Preset `experiments/lista6/output_mlp.json` porównuje MLP o szerokości 32 i 64
dla modelu z dwunastoma warstwami Self-Attention i `d_model=32`.
Funkcja przyjmuje też `output_dir` (domyślnie `results/lista6`), `seed`
(domyślnie 42) i `device` (domyślnie `auto`, czyli CUDA, jeśli jest dostępna,
lub CPU). Zwraca ścieżkę wspólnego katalogu uruchomienia z plikiem `config.json`.
Każdy podfolder wariantu zawiera `history.csv` z metrykami train i validation
po każdej epoce, `best_model.pt` z najniższą walidacyjną perplexity oraz
`last_model.pt` z wagami po ostatniej epoce. Do odtworzenia sieci przekaż
`model_config` z checkpointu do `NameTransformer`, a następnie wczytaj jego
`state_dict`.

### Generowanie imion

```bash
uv run lista6 generate results/lista6/RUN/baseline/best_model.pt \
  --temperature=0.8 --top-k=5 --count=20 --seed=42
```

Polecenie wczytuje checkpoint i wypisuje po jednym imieniu na wiersz.
Temperatura poniżej 1 skupia prawdopodobieństwo na znakach z najwyższymi
logitami, a temperatura powyżej 1 wyrównuje rozkład. Domyślna temperatura to 1.
`--top-k` ogranicza losowanie do najwyżej ocenionych dozwolonych tokenów
(od 1 do 27). Pominięcie flagi pozostawia wszystkich dozwolonych kandydatów.
Domyślnie polecenie generuje 10 imion z ziarnem 42 i używa `--device=auto`.
Generowanie kończy się po wylosowaniu `EOS` albo po osiągnięciu limitu
długości wynikającego z pojemności checkpointu.

W Pythonie użyj `from lista6.generation import generate_names`.
Funkcja przyjmuje te same ustawienia i zwraca listę imion.

### DPO z preferencją według kraju

```bash
uv run lista6 dpo KATALOG_DANYCH results/lista6/RUN/baseline/best_model.pt \
  --country=PL --probabilities=0.60,0.75,0.90
```

Wskaż katalog danych użyty podczas treningu checkpointu. Polecenie odtwarza
przypisania krajów z oryginalnych CSV wymienionych w manifeście i sprawdza ich
sumy SHA-256. Dla każdej długości paruje imiona występujące wyłącznie w wybranym
kraju z imionami bez przypisania do tego kraju. Dobór odbywa się osobno
w treningu i walidacji. Każdy wariant korzysta z tych samych par. Parametr
`--probabilities` ustala, w jakiej części par imię z wybranego kraju jest
oznaczone jako preferowane. Domyślne ustawienia to 5 epok, `beta=0.1`,
`learning-rate=0.0001`, batch 64 par i ziarno 42.

Wyniki trafiają do nowego katalogu pod `results/lista6/dpo/`. Każdy wariant
zapisuje pary treningowe i walidacyjne, `history.csv` od epoki 0,
`best_model.pt` wybrany według walidacyjnej straty DPO oraz `last_model.pt`.
Historia i wykresy obejmują cross-entropy i perplexity dla całego testu,
imion wyłącznie z wybranego kraju oraz imion bez przypisania do tego kraju.
Imiona wspólne dla wybranego kraju i innych krajów wchodzą do metryk całego
testu. Pusta grupa ma liczebność zero i puste pola metryk. Zapisane checkpointy
można od razu podać do `lista6 generate` lub `lista6 test`.

Porównanie wielkości puli FR przy tej samej liczbie kroków optymalizatora:

```bash
uv run lista6 dpo KATALOG_DANYCH CHECKPOINT_MLP64 \
  --country=FR --pair-sizes=3059,all --probabilities=0.60,0.75,0.90 \
  --max-steps=610 --eval-every-steps=48 --max-validation-perplexity-increase=0.05
```

Mniejsza pula jest podzbiorem pełnej puli i dziedziczy jej etykiety preferencji.
W trybie krokowym każdy wariant zużywa tę samą liczbę batchy, również gdy musi
powtórzyć przejście przez pulę. Podany limit wybiera checkpoint o najniższej
perplexity na walidacyjnej grupie wyłącznie FR przy wzroście perplexity całej
walidacji najwyżej o 5%. Krok 0 też bierze udział w wyborze.

`summary.csv` porównuje wybrane kroki i ich metryki. Przy porównywaniu wielu
pul domyślnie zestawia też 2048 generacji na checkpoint. Opcja
`--generation-count` zmienia tę liczbę. Imię bez dopasowania w zapisanym
zbiorze trafia do grupy nieznanej. Dla porównania pul katalog `plots/` zawiera
osobny katalog dla każdej liczebności, np. `pairs_3059/` i `pairs_39026/`.
W każdej puli katalogi `p0.6/`, `p0.75/` i `p0.9/` zawierają wykresy
poszczególnych poziomów preferencji z niezależnymi skalami.
Podkatalogi `all/`, `country_only/` i `other/` zawierają wykresy pojedynczych
grup. Na dłuższych przebiegach pliki z końcówką `_early` pokazują pierwszych
pięć zapisanych pomiarów po punkcie startowym. Puste kółko wskazuje checkpoint
wybrany na walidacji, a pozioma linia pokazuje wynik modelu bazowego.
Pełny wykres perplexity używa oznaczonej skali logarytmicznej, jeśli stosunek
najwyższej wartości do najniższej wynosi co najmniej 10.
`uv run lista6 dpo-plots KATALOG_PRZEBIEGU` odtwarza wykresy z zapisanych
historii, także dla starszych przebiegów.

### DPO na wybranych parach z generacji

```bash
uv run lista6 dpo-pairs KATALOG_DANYCH CHECKPOINT_MLP64 \
  experiments/lista6/generated_preferences.json --epochs=10 --batch-size=4
```

Plik JSON zawiera osobne listy `train` i `test`. Każda para określa imię
`chosen` i `rejected`. Zestaw przykładowy powstał z 320 probabilistycznych
generacji i zawiera 16 par treningowych oraz 6 par testowych. Polecenie
zapisuje wyniki par testowych przed i po dostrojeniu, metryki całego
oryginalnego zbioru testowego i checkpoint z ostatniej epoki.

### Wykresy treningu

```bash
uv run lista6 plots results/lista6/KATALOG_TRENINGU
```

Wskaż katalog wypisany przez `lista6 train` po `Wyniki:`. Polecenie czyta
`history.csv` z podfolderów wariantów i porównuje cross-entropy, perplexity
i trafność następnego tokena po kolejnych epokach, osobno dla treningu
i walidacji. Zapisuje pliki PNG i PDF w podkatalogu `plots/`.
`--output-dir` pozwala wskazać inny katalog.

### Test checkpointów

```bash
uv run lista6 test KATALOG_DANYCH \
  results/lista6/RUN/small/best_model.pt \
  results/lista6/RUN/wide/best_model.pt --device=auto --batch-size=64
uv run lista6 analyze KATALOG_WYNIKÓW/predictions.csv
```

Wskaż przetworzony katalog danych użyty podczas treningu. Polecenie `test`
ocenia checkpointy na jego zbiorze testowym i zapisuje wspólne
`summary.csv` oraz po jednym podfolderze na checkpoint. Domyślna ścieżka
wyników to `results/lista6/test`. Można ją zmienić przez `--output-dir`.

`predictions.csv` ma po jednym wierszu na przewidywany znak lub `EOS`.
Model na każdej pozycji otrzymuje rzeczywisty prefiks. Na podstawie CSV
polecenia `test` i `analyze` zapisują obok niego `metrics.csv`,
`confusion_matrix.csv`, `by_position.csv` i `by_name_length.csv`.
`analyze` potrzebuje jedynie zapisanego CSV.

### Wykresy wyników testowych

```bash
uv run lista6 test-plots results/lista6/test/KATALOG_TESTU
```

Komenda czyta zapisane tabele i zapisuje PNG oraz PDF w podkatalogu `plots/`.
W katalogu głównym raportu są wspólne porównanie metryk i macierz pomyłek.
W `plots/by_run/` każdy przebieg treningowy ma osobny zestaw wykresów
perplexity i trafności, rozbicia według pozycji i długości imienia oraz
macierz pomyłek dla najlepszego checkpointu z danego przebiegu.
Wspólna macierz domyślnie pokazuje checkpoint z najniższą testową perplexity.
`--confusion-model` zmienia ją na checkpoint wskazany nazwą podfolderu
z kolumny `directory` w `summary.csv`. `--output-dir` zmienia katalog zapisu.

### Diagnostyka pojedynczego checkpointu

```bash
uv run lista6 diagnose results/lista6/test/KATALOG_TESTU/KATALOG_CHECKPOINTU
```

Komenda czyta `predictions.csv` i zapisuje w `diagnostics/` wykresy PNG i PDF
oraz tabele CSV. Raport obejmuje macierz i ranking zamian liter, wyniki według
pozycji i długości imienia oraz precyzję i czułość `EOS`. Macierz zamian liter
uwzględnia pozycje, na których zarówno celem, jak i predykcją była litera.
Trafność według pozycji i długości uwzględnia wszystkie cele literowe,
w tym przypadki, w których model przewidział `EOS`.

## Uruchamianie skryptów

Po `uv sync` dostępne są wspólne polecenia obsługiwane przez Python Fire:

| Polecenie | Działanie |
|---|---|
| `uv run lista1 plots` | Eksploracja danych i wykresy |
| `uv run lista1 classify` | Klasyfikacja z listy 1 |
| `uv run lista2 tests` | Eksperymenty z listy 2 |
| `uv run lista2 compare_gaussian_nb` | Porównanie z Gaussian NB |
| `uv run lista2 summary_barplots path/to/summary.csv` | Wykresy z zapisanego podsumowania |
| `uv run lista3 tests` | Eksperymenty z listy 3 |
| `uv run lista4 comparison` | Porównania modeli PyTorch |
| `uv run lista4 depth_seed_check` | Dwie warstwy: trzy seedy PyTorch i zapisany przebieg NumPy |
| `uv run lista4 compare_logits` | Logity po wyrównaniu inicjalizacji i precyzji |
| `uv run lista4 compare_bce` | Historyczna i stabilna BCE na tych samych logitach |
| `uv run lista4 compare_gradients` | Gradienty wag i biasów oraz 100 aktualizacji GD |
| `uv run lista4 report --torch-dir=KATALOG` | Wykresy i tabele NumPy / PyTorch z zapisanych wyników |
| `uv run utils clear_plots` | Czyszczenie wykresów z listy 1, z zachowaniem najnowszego katalogu |

Pomoc: `uv run lista3 -- --help` lub `uv run lista3 tests -- --help`.
Nazwy flag można zapisywać z myślnikami, np. `--output-dir=wyniki`.
Dotychczasowe polecenia z podkreśleniami między numerem listy a funkcją
oraz samodzielne aliasy czyszczenia zostały zastąpione powyższymi poleceniami.

Przykłady narzędzi:

```bash
uv run lista2 compare_gaussian_nb --alfa=0.01 --epochs=2000
uv run utils clear_plots --plots-path=src/lista2/plots
uv run utils clear_plots src/lista1/plots --all
```

`clear_plots` usuwa podkatalogi wskazanego folderu. Bez `--all` zachowuje
najnowszy według czasu modyfikacji; z `--all` usuwa wszystkie podkatalogi.
Ścieżkę podaj pozycyjnie albo przez `--plots-path`, nigdy jednocześnie.

## Lista 4 - raport porównawczy z listą 3

### Kontrola zgodności obliczeń

```bash
uv run lista4 compare_logits
uv run lista4 compare_bce
uv run lista4 compare_gradients
```

Każdy skrypt posiada własne `declare_groups()` w module
`src/lista4/comparison/compare_*.py`. Logity i BCE mają wizualizacje,
natomiast porównanie gradientów zapisuje wyłącznie dane i tabele.
Wspólna obsługa danych, kopiowania wag,
pomiarów błędów i zapisu znajduje się w `diagnostic_common.py`.

Domyślne dane to cache `src/lista4/results/comparison/depth_seed_check/processed_data.npz`.
Można wskazać `--data-path=inny_cache.npz` zawierający `x_train` (próbki, cechy)
i `y_train` (etykiety binarne). Skrypty nie pobierają danych i nie trenują pełnych eksperymentów.
Cache powstaje przy `uv run lista4 depth_seed_check`, ale można też dostarczyć własny.

Logity porównujemy w siedmiu celowo dobranych przypadkach: trzy etapy wyrównania
warunków dla `[25,25]`, model liniowy, jedna i trzy warstwy ukryte oraz duża
inicjalizacja jednej warstwy. BCE porównujemy na siatkach `[-10,10]`, `[-100,100]`
dla etykiet 0 i 1 oraz na rzeczywistych logitach sieci przed treningiem.
Gradienty sprawdzamy dla `[25,25]` z pełnym batchem, batchem 1 i 32, jednej
warstwy z `std=10` oraz kontroli float32. Każdy z pięciu przypadków wykonuje
10 000 aktualizacji GD, zachowując wspólną kolejność próbek i ostatni niepełny batch.
Tabela `checkpoints.csv` zestawia maksymalne różnice gradientów (łącznie dW i db)
i parametrów (łącznie W i b) dla stanów od 0 do 100, 1000 oraz 10 000 aktualizacji.
Są to maksima z całego przedziału, a nie tylko błędy w jego ostatnim punkcie.
Liczba aktualizacji nie oznacza liczby epok.

Punktem odniesienia jest CPU i float64 w obu modelach. Kontrola float32 zmienia
wyłącznie precyzję PyTorch; NumPy pozostaje float64. Wagi są kopiowane bez
wcześniejszego zaokrąglania, poza celowo niezależną inicjalizacją w pierwszym
etapie porównania logitów. Historycznej BCE nie modyfikujemy: stabilna NumPy BCE
jest osobnym wariantem diagnostycznym, co pozwala wskazać źródło różnic strat.

Każde uruchomienie dostaje nowy katalog z datą w
`src/lista4/results/comparison/numerical_checks/{logits,bce,gradients}/`.
W porównaniach logitów i BCE oprócz zbiorczych figur każdy panel jest zapisywany osobno w podkatalogu
`individual/`, jako PNG 300 dpi i wektorowy PDF, np. `alignment_panel_01.png`.
Numeracja odpowiada kolejności wierszami, od lewej do prawej. Pojedyncze wykresy
zachowują tytuły, podpisy osi, skale i legendy. Tak samo eksportowane są panele
poleceń `lista4 report` i `lista4 depth_seed_check`.
`--output-dir=KATALOG` zmienia katalog nadrzędny, w którym powstaje nowa migawka.
Zapisujemy `summary.csv` oraz wartości porównywanych logitów i BCE w CSV. Logity i BCE mają dodatkowo
wykresy PNG 300 dpi oraz PDF. Kontrola gradientów zapisuje zwięzłą tabelę
`comparison.csv` (maksymalne błędy dW, db, wag i biasów dla każdego przypadku)
oraz szczegóły w `summary.csv`, `steps.csv` i `losses.csv`. Skrypty nie generują
README, metadanych ani kopii danych i parametrów w katalogach wyników.
`max_normalized_error <= 1` oznacza zgodność w tolerancji (`atol=1e-10`, `rtol=1e-8`
dla float64; `atol=1e-6`, `rtol=1e-5` dla kontroli float32). Zera pozostają zerami
także na wykresach. Przekroczenia tolerancji i wartości niefinitywne są raportowane.

### Porównanie przebiegów uczenia

Kontrolę wpływu inicjalizacji dla dwóch warstw ukrytych uruchomisz poleceniem
`uv run lista4 depth_seed_check`. Kod znajduje się w
`src/lista4/comparison/depth_seed_check.py`. Uruchamia trzy przebiegi na CPU
(seedy 0, 1, 2; po 10 000 epok) i porównuje je z NumPy wskazanym w tabeli
`src/lista4/results/comparison/report/comparison.csv`, która musi już istnieć.
Zapisuje i nadpisuje wyniki w `src/lista4/results/comparison/depth_seed_check/`,
w tym wykres PNG/PDF, historie, metryki, przetworzone dane i początkowe wagi.

Po zapisaniu wyników PyTorch wygeneruj zestawienie bez ponownego treningu:

```bash
uv run lista4 report \
  --torch-dir=src/lista4/results/comparison/11:05_18_10 \
  --numpy-dir=src/lista3/results \
  --output-dir=src/lista4/results/comparison/report
```

Raport zawiera cztery figury główne, aneks z krzywymi grup (PNG 300 dpi i PDF),
zbiorczy `report.pdf`,
`comparison.csv`, `coverage.csv` i `sources.json`.
Wyniki końcowe obejmują wyłącznie ukończone pary
o zgodnych konfiguracjach i budżetach epok. Braki i niepoprawne CSV są opisane
w `coverage.csv`, więc raport można wygenerować również z niepełnych wyników.

Legacy CSV PyTorch nie zawierają metadanych: raport korzysta z jawnej mapy
36 wariantów dla 25 cech, 242/61 próbek, seedu modelu 0 i podziału 42.
Przy innych ustawieniach należy najpierw uaktualnić mapę w `report_data.py`.
To porównanie pojedynczych realizacji: NumPy i PyTorch mają inne generatory
losowe oraz precyzję obliczeń, a dla skrajnych predykcji różni się obliczanie BCE.

Katalog wyjściowy musi być nowy lub pusty i oddzielony od danych wejściowych.
Kolejną migawkę po zakończeniu treningu zapisz pod nową nazwą, np.
`--output-dir=src/lista4/results/comparison/report_complete`, aby nie mieszać wykresów z różnych uruchomień.

Wykresy, tabele i zbiorczy PDF pozostają w `src/lista4/results/comparison/`.
Katalog `reports/` jest przeznaczony na gotowe raporty `.docx`.

## Lista 3 — eksperymenty MLP i regresji logistycznej

```bash
uv run lista3 tests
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

Domyślne `test_case1` korzysta z `build_test_groups()`, gdzie aktywna jest tylko grupa `depth`: sześć
konfiguracji o niezmienionych ustawieniach. Pozostałe grupy są zakomentowane.
Wspólne konfiguracje aktywnych grup są trenowane raz i wykorzystywane ponownie.
Regresja pojawia się wyłącznie po włączeniu odpowiednich grup porównania modeli.

### test_case2 — batchowanie, inicjalizacja i optymalizator

```bash
uv run lista3 tests --test-case=test_case2
```

Drugi przypadek korzysta z tego samego runnera, preprocessingu i zapisu wyników.
Wspólny baseline jest zgodny z pierwszym eksperymentem: normalne wagi z
odchyleniem `0.01`, zerowe biasy, full-batch GD, learning rate `0.01`, seed `0`,
dane standaryzowane. Domyślny budżet wynosi 10 000 epok.

| Grupa | Zmieniany czynnik | Pozostałe ustawienia |
|---|---|---|
| `batching` | cały trening, pojedyncze próbki, mini-batch 32 | normalne `std=0.01`, GD |
| `initialization` | normalne `std=0.01`, `std=1`, He, normalne `std=10` | full-batch GD |
| `optimizer` | GD, Adam | normalne `std=0.01`, full-batch |

Baseline jest liczony raz i współdzielony pomiędzy grupami: łącznie siedem
unikalnych konfiguracji. Każda grupa zmienia tylko jeden czynnik. Porównanie
inicjalizacji dotyczy wyłącznie warstw ukrytych; wyjście we wszystkich
wariantach ma normalne wagi z odchyleniem `0.01`. Adam zachowuje learning rate
`0.01` oraz domyślne `beta1=0.9`, `beta2=0.999`, `epsilon=1e-8`.
SGD i mini-batch tasują próbki w każdej epoce. Duże odchylenie `10` nie oznacza
automatycznie statusu `failed`: zapisujemy również skończone, słabe wyniki.

Domyślnie jest jedna warstwa ukryta szerokości `d`. Liczbę warstw ustawiamy
w deklaracji w `src/lista3/experiments/test_cases/__init__.py`:

```python
"test_case2": partial(build_test_case2, hidden_layer_count=1),
```

Każda warstwa ukryta ma szerokość `d`. `test_case1` pozostaje niezależne od tej
deklaracji; bez `--test-case` nadal uruchamia się pierwszy przypadek.

Wyniki drugiego przypadku trafiają do unikalnego katalogu pod
`src/lista3/results/test_case2/`. `--output-dir DIR` zastępuje katalog nadrzędny
bez dodawania podkatalogu `test_case2`. Standardowe opcje `--epochs`, `--seed`
i `--metric-interval` działają dla obu przypadków.

Oprócz standardowych ośmiu wykresów grupy powstają `dashboard_updates.png`
oraz cztery osobne krzywe z przyrostkiem `_updates.png`, o osi X oznaczającej
liczbę aktualizacji parametrów. Razem z indywidualnymi planszami daje to
46 PNG. Historie CSV zawierają `updates_completed`; podsumowania drugiego
przypadku zapisują również nazwę przypadku, liczbę warstw i krótkie etykiety.
Wykresy zachowują rzeczywiste końce krzywych: równy budżet epok nie oznacza
równej liczby aktualizacji. Nie przycinamy przebiegów do wspólnego budżetu.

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
  ukrytej z ReLU. Liniowe wyjście zachowuje odchylenie `std`; opcjonalne
  `output_std` nadpisuje tylko odchylenie wyjścia. Domyślne `output_std=None`
  zachowuje wcześniejsze działanie. Biasy są zerowe.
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

Parametry inicjalizacji, optymalizatora i batchowania wybieramy w konfiguracji
Python. Flaga `--test-case` wybiera gotowy przypadek. Domyślnie nadal działa normalna inicjalizacja z odchyleniem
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
Podsumowanie zapisuje również metodę inicjalizacji, odchylenie wyjścia
(`output_initialization_std`) i rzeczywiste odchylenia
poszczególnych warstw (`layer_initialization_stds`), optymalizator i jego
parametry, żądany i efektywny batch size, efektywne tasowanie, liczbę
aktualizacji na epokę i wykonanych aktualizacji. Dla He pojedyncze
`initialization_std` jest puste, ponieważ warstwy mają różne odchylenia.

Opcje: `--test-case {test_case1,test_case2}`, `--epochs N`, `--seed N`,
`--metric-interval N` i `--output-dir DIR`.
Pobranie Heart Disease wymaga dostępu do UCI. Po instalacji pakietu dostępna
jest komenda `uv run lista3 tests`. Dotychczasowy pojedynczy eksperyment można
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
│   ├── plots.py         # wykresy grup i pojedynczych przebiegów
│   └── test_cases/      # rejestr przypadków i deklaracja test_case2
└── run_test.py          # punkt wejścia CLI
```

Klasy sieci importujemy np. przez `from lista3.nn import MLP, Layer, Relu`.

Testy automatyczne bez pobierania danych:

```bash
PYTHONPATH=src MPLBACKEND=Agg .venv/bin/python -m unittest discover -s tests -v
```

## Lista 2 — zapisane wyniki

```bash
uv run lista2 summary_barplots path/to/summary.csv
```

Skrypt zapisuje trzy PNG (F-score, precision, recall) w `barplots/<timestamp>/`
obok pliku wejściowego. Pokazuje końcowe wartości, etykiety liczbowe oraz
zawężoną oś Y dopasowaną do danych. Nie powtarza uczenia ani nie zmienia CSV.

Opcje: `--full-scale` ustawia oś Y od zera, `--exclude-baseline` pomija wspólny
baseline, a `--output-dir DIR` zmienia katalog główny zapisu wykresów.

### Baseline CIFAR-10 (lista 4)

```bash
uv run lista4 baseline
uv run lista4 baseline --epochs=20 --batch-size=128 --learning-rate=0.001 --seed=0 --device=cpu
```

Baseline wykorzystuje `NeuralNetwork`, `train_one_epoch` i `evaluate(task='multiclass')`.
Jest to MLP `3072 → 512 → 256 → 10` z ReLU, spłaszczaniem obrazów RGB 32×32
oraz stratą `CrossEntropyLoss`. Wyjście zawiera logity, a klasę wybiera `argmax`.
Domyślnie używa Adam, 20 epok, batcha 128 i seeda 0. `--device=auto` wybiera CUDA,
jeżeli jest dostępna; w przeciwnym razie CPU. Można też wskazać `--device=cuda`.

CIFAR-10 jest pobierany do `data/CIFAR10` (opcjonalnie `--data-dir=KATALOG`).
Oficjalne 50 000 próbek treningowych dzielimy ze stratyfikacją na 45 000 treningowych
oraz 5000 walidacyjnych. Obrazy skalujemy do `[0,1]`, a następnie normalizujemy
średnią i odchyleniem `0.5` w każdym kanale, bez augmentacji. Próbki są mieszane
wyłącznie podczas treningu. Ostatni niepełny batch nie jest odrzucany.

Model wybierany jest według najmniejszej straty walidacyjnej, z uwzględnieniem
stanu przed treningiem (epoka 0). Oficjalny zbiór testowy (10 000 obrazów) służy
do końcowej oceny wybranego modelu, nie do wyboru epoki ani hiperparametrów.
`accuracy` jest odsetkiem poprawnych odpowiedzi; F1, precision i recall są
makrośrednimi dla wszystkich 10 klas. Ten sam seed odtwarza podział danych,
inicjalizację i kolejność batchy, ale nie gwarantuje identycznych bitowo wyników
na różnych urządzeniach i wersjach bibliotek.

Każde uruchomienie tworzy osobny katalog w `src/lista4/results/baseline/`
(opcjonalnie pod `--output-dir=KATALOG`) z plikami:

- `history.csv`: strata, accuracy i makrośredni F1 (`train_f1_score_avg`,
  `validation_f1_score_avg`) po każdej epoce oraz średnia
  strata batchy w trakcie aktualizacji (`mean_batch_loss`, brak dla epoki 0).
- `metrics.csv`: końcowe metryki testowe oraz numer wybranej epoki.
- `best_model.pt`: `state_dict`, konfiguracja, nazwy klas, epoka i strata walidacyjna.
- `confusion_matrix.csv`: wiersze to klasy rzeczywiste, kolumny — przewidywane.
- `loss.png/pdf`, `accuracy.png/pdf`, `f1_score_avg.png/pdf`,
  `confusion_matrix.png/pdf`: wykresy do raportu.

Odtworzenie modelu do dalszych eksperymentów:

```python
import torch
from lista4.baseline.run_baseline import build_model

checkpoint = torch.load('KATALOG_WYNIKOW/best_model.pt', map_location='cpu', weights_only=True)
model = build_model()
model.load_state_dict(checkpoint['state_dict'])
model.eval()
# Dane wejściowe muszą mieć tę samą transformację co przy treningu.
```

## Lista 5.1 — porównywanie architektur CNN

Wymagana flaga `--group` wybiera jedną grupę. Baseline CNN trenujemy osobno
i porównujemy jego zapisane wyniki z wynikami pozostałych grup.

```bash
uv run lista5 architecture --group=baseline
uv run lista5 architecture --group=channels
uv run lista5 architecture --group=depth
uv run lista5 architecture --group=kernels

uv run lista5 architecture_report KATALOG_URUCHOMIENIA
uv run lista5 architecture_test KATALOG_URUCHOMIENIA/runs/WARIANT/0/best_model.pt
```

| Grupa | Modele |
|---|---|
| `baseline` | Kanały 32–32–64 i filtry 3×3 |
| `channels` | Kanały 16–16–32 lub 48–48–96 |
| `depth` | Jedna lub pięć konwolucji |
| `kernels` | Filtry 1×1 lub 5×5 we wszystkich konwolucjach |

W wariancie z jedną konwolucją warstwa `3→64` poprzedza oba poolingi.
W wariancie z pięcioma konwolucjami dokładamy dwie środkowe warstwy `32→32`
względem baseline’u. W obu przypadkach klasyfikator zachowuje wejście
o rozmiarze 4096. Wcześniejsze warianty z dwiema i czterema konwolucjami
pozostają dostępne przy odtwarzaniu zapisanych modeli.

Domyślnie każda grupa korzysta z 20 epok, batch size 128, learning rate 0.001
i seedu modelu 0. Do porównania użyj tego samego urządzenia i tych samych
ustawień we wszystkich czterech wywołaniach. Konwolucje korzystają z
inicjalizacji He normal, klasyfikator z Xavier uniform, a biasy startują od
zera. Przy tym samym seedzie warstwy o tej samej roli i wymiarach zaczynają
od identycznych wag.

Porównania wykorzystują podział CIFAR-10 z listy 4 i Adam bez weight decay.
Seed podziału (`--split-seed=0`) jest niezależny od seedów modeli. Dla każdego
seedu runner resetuje generator tasowania przed treningiem kolejnego wariantu.
Po każdej epoce, w tym epoce 0, mierzy metryki całego treningu i walidacji
w trybie `eval`. Trenuje przez wszystkie zadane epoki. Przy równej stracie
walidacyjnej checkpoint `best_model.pt` zachowuje wcześniejszą epokę.

Każde uruchomienie zapisuje konfigurację, indeksy podziału, `groups.csv`,
`summary.csv` oraz historie i checkpointy w osobnym podkatalogu
`src/lista5/results/architecture/`. Dodatnia luka oznacza wyższą stratę
na walidacji lub niższą wartość metryki klasyfikacji na walidacji.
Wykresy PNG i PDF można odtworzyć z katalogu wynikowego bez treningu.

Wykresy grup i wariantów pokazują wspólny baseline CNN jako niebieską
przerywaną linię. Raport szuka najnowszego zgodnego przebiegu `cnn_baseline`
w sąsiednich katalogach wynikowych. Możesz też wskazać go wprost:

```bash
uv run lista5 architecture_report KATALOG_GRUPY \
  --cnn-baseline-dir=KATALOG_BASELINE_CNN --output-dir=KATALOG_WYKRESOW
```

Raport sprawdza seed, indeksy podziału i ustawienia treningu. Bez
`--output-dir` zapisuje wykresy w katalogu przebiegu.

MLP z listy 4 jest wczytywany z najnowszego dostępnego katalogu baseline’u.
`--baseline-dir` pozwala wskazać konkretny katalog. Raport zapisuje jego
historię i podsumowanie walidacyjne w CSV, a `config.json` zawiera źródło i różnice
w warunkach treningu. Historyczny baseline ma jeden seed, więc przy wielu
seedach odpowiada bezpośrednio tylko przebiegowi z tym samym seedem.
Oficjalny test uruchamia się osobnym poleceniem dla wybranego checkpointu.
Do odtworzenia modelu potrzebna jest jego oryginalna deklaracja w rejestrze.

## Lista 5.1 — porównywanie regularyzacji

Zestaw obejmuje siedem przebiegów na `cnn_baseline`. Każdy model startuje od
zera. Używamy jednego podziału CIFAR-10 (`split_seed=0`), seedu modelu `0`,
20 epok, batcha `128` i AdamW z learning rate `0.001`. Uruchom wszystkie
grupy na tym samym urządzeniu.

```bash
uv run lista5 regularization --group=baseline --model=cnn_baseline
uv run lista5 regularization --group=dropout --model=cnn_baseline
uv run lista5 regularization --group=weight_decay --model=cnn_baseline
uv run lista5 regularization --group=batch_norm --model=cnn_baseline
```

| Grupa | Warianty |
|---|---|
| `baseline` | `baseline`: weight decay 0, bez Dropout i BatchNorm |
| `dropout` | `dropout_025`, `dropout_050`: p = 0.25 lub 0.50 przed ostatnią warstwą liniową |
| `weight_decay` | `decay_001`, `decay_010`: weight decay 0.01 lub 0.10 |
| `batch_norm` | `bn_final`, `bn_all`: BatchNorm przed ReLU po ostatniej albo po każdej konwolucji |

Każdy wariant zmienia jeden czynnik względem baseline’u. Deklaracje są w
`src/lista5/regularization/config.py`.

```bash
uv run lista5 regularization_report \
  --baseline-dir=KATALOG_BASELINE \
  --dropout-dir=KATALOG_DROPOUT \
  --weight-decay-dir=KATALOG_WEIGHT_DECAY \
  --batch-norm-dir=KATALOG_BATCH_NORM
```

Raport wymaga katalogu baseline’u i co najmniej jednego katalogu techniki.
Można też podać `--weight-decay-dir` i `--batch-norm-dir`. Wyniki treningu
trafiają do `src/lista5/results/regularization/`, a raporty do
`src/lista5/results/regularization_reports/`. W obu poleceniach
`--output-dir` wskazuje inny katalog nadrzędny.

Raport sprawdza zgodność warunków i łączy przebiegi według seedu.
`comparison.csv` podaje wartości wariantu i baseline’u oraz ich różnicę
(wariant minus baseline). Accuracy i macro F1 odczytujemy z epoki o najmniejszej
stracie walidacyjnej danego modelu. Przeuczenie oceniamy również przez wzrost
straty walidacyjnej od minimum do końca treningu oraz końcową lukę między
treningiem a walidacją. `coverage.csv` pokazuje status przebiegów, również
tych bez pełnych wyników. Wykresy PNG i PDF obejmują trening i walidację.

### Dogrywka Dropout 0.50

Aby sprawdzić ten sam wariant przez 40 epok bez restartu AdamW, uruchom od zera:

```bash
uv run lista5 regularization --group=dropout --model=cnn_baseline \
  --variant=dropout_050 --epochs=40 --device=cuda:0
```

Porównaj epoki 20 i 40 w zapisanej historii tego przebiegu. Bez
`--variant` polecenie trenuje wszystkie warianty wybranej grupy.

Poniższe polecenie dodaje 20 epok do zapisanego przebiegu Dropout:

```bash
uv run lista5 regularization_extend \
  src/lista5/results/regularization/20261126_140424_h5_qofos/runs/dropout_050/0/last_model.pt \
  --additional-epochs=20
```

Polecenie ładuje końcowe wagi, zachowuje podział danych oraz urządzenie
i tworzy świeży AdamW. Generatory losowe startują ponownie od zapisanego
seedu. To dogrywka od wag z epoki 20, a jej wykres pokazuje miejsce restartu.
W nowym katalogu w `src/lista5/results/regularization_extensions/` znajdziesz
historię epok 0–40, porównanie punktów w `summary.csv` i checkpointy
najlepszej oraz ostatniej epoki dogrywki. `--output-dir` zmienia katalog
nadrzędny wyników.
## Lista 5.2 — transfer learning na CIFAR-10

Jednorazowo przygotuj dane i wagi, a następnie uruchom próbę na CPU:

```bash
uv run lista5 transfer_prepare
uv run --offline --no-sync lista5 transfer_smoke
```

`transfer_prepare` weryfikuje CIFAR-10 w `data/CIFAR10/` i zapisuje oficjalne
wagi ImageNet dla ResNet18 i MobileNetV3 Small w `downloads/lista5_2/` (ok. 57 MB
łącznie). Poprawny lokalny cache jest używany ponownie. Przerwany transfer
pozostawia plik `.part` do wznowienia. Jeśli CDN jest niedostępny, opcja
`--import-weights-dir=KATALOG` przyjmuje oba oryginalne pliki
`resnet18-f37072fd.pth` i `mobilenet_v3_small-047dcff4.pth`. Na świeżej
instalacji można wskazać oryginalne archiwum `cifar-10-python.tar.gz` przez
`--cifar-archive=PLIK`. `--data-dir` i `--weights-dir` zmieniają katalogi danych i wag.
Próba sprawdza oba modele przy 32×32 i 224×224, w tym aktualizację głowy,
zamrożenie ekstraktora i odczyt checkpointu.

```bash
uv run --offline --no-sync lista5 transfer_train KONFIGURACJA.json
uv run --offline --no-sync lista5 transfer_test KATALOG_URUCHOMIENIA/best_model.pt
```

Każde uruchomienie treningu odpowiada jednej konfiguracji JSON:

| Pola | Znaczenie |
| --- | --- |
| `model`, `image_size` | `resnet18` lub `mobilenet_v3_small`, wejście 32 lub 224 |
| `epochs`, `batch_size`, `seed`, `split_seed` | Liczba epok, rozmiar partii (min. 2), seed modelu i seed podziału danych |
| `frozen_epochs`, `head_lr` | Liczba początkowych epok z zamrożonym ekstraktorem, learning rate głowy |
| `extractor_lr` | Wymagany, jeśli ekstraktor jest odblokowywany |
| `head_hidden_size` | Opcjonalny rozmiar warstwy ukrytej. Bez pola głowa jest liniowa |
| `train_per_class`, `validation_per_class` | Opcjonalne limity obrazów na klasę w odpowiednich podziałach |

Trening i test przyjmują `--device=auto`, `cpu` lub `cuda`. Trening zapisuje
konfigurację, indeksy podziału, historię i checkpoint wybrany według straty
walidacyjnej w `src/lista5/results/transfer/`. Przy 32×32 z odblokowywanym
ekstraktorem trening pomija ostatnią partię, jeśli miałaby tylko jeden obraz.

### Pięć przebiegów na jednym seedzie

Uruchom polecenia osobno w podanej kolejności. Każde trenuje przez 6 epok na
pełnym podziale 45 000/5 000 z seedem modelu i podziału równym 0.

```bash
uv run --offline --no-sync lista5 transfer_train experiments/lista5_2/B.json --device=cuda --output-dir=src/lista5/results/transfer/B
uv run --offline --no-sync lista5 transfer_train experiments/lista5_2/D.json --device=cuda --output-dir=src/lista5/results/transfer/D
uv run --offline --no-sync lista5 transfer_train experiments/lista5_2/A.json --device=cuda --output-dir=src/lista5/results/transfer/A
uv run --offline --no-sync lista5 transfer_train experiments/lista5_2/C.json --device=cuda --output-dir=src/lista5/results/transfer/C
uv run --offline --no-sync lista5 transfer_train experiments/lista5_2/E.json --device=cuda --output-dir=src/lista5/results/transfer/E
```

Każde uruchomienie wypisuje dokładny katalog z datą i unikalnym sufiksem.
Historia jest aktualizowana po każdej epoce. Przed uruchomieniem następnego
wariantu sprawdź, czy istnieje `run_summary.json` z czasem i nazwą checkpointu.
Po przerwaniu treningu zapisane artefakty pozostają w katalogu. Ponowne
wywołanie zaczyna trening od początku w nowym katalogu.

### Porównanie po treningu

Utwórz `src/lista5/results/transfer/runs.json`, podstawiając rzeczywiste nazwy
katalogów przebiegów. Ścieżki względne są liczone od katalogu tego pliku.

```json
{
  "A": "A/KATALOG_PRZEBIEGU",
  "B": "B/KATALOG_PRZEBIEGU",
  "C": "C/KATALOG_PRZEBIEGU",
  "D": "D/KATALOG_PRZEBIEGU",
  "E": "E/KATALOG_PRZEBIEGU"
}
```

```bash
uv run --offline --no-sync lista5 transfer_compare src/lista5/results/transfer/runs.json
uv run --offline --no-sync lista5 transfer_compare src/lista5/results/transfer/runs.json --variants=B,D
```

Pierwsze polecenie porównuje strategie A/B/C, rozdzielczości B/D i architektury
B/E. Drugie generuje osobne zestawienie wybranych wariantów. Każde porównanie
zapisuje tabele, wykresy i `winner.json` w nowym katalogu. Do oficjalnego testu
użyj checkpointu wskazanego przez porównanie wszystkich pięciu wariantów.

```bash
uv run --offline --no-sync lista5 transfer_test KATALOG_URUCHOMIENIA/best_model.pt --device=cuda
```

Test odtwarza model z checkpointu i ocenia wszystkie 10 000 oficjalnych obrazów.
Zapisuje `metrics.csv`, `confusion_matrix.csv` i `predictions.csv` z indeksem
obrazu od zera, klasą rzeczywistą i przewidzianą oraz informacją o trafieniu.
`attribution_samples.json` zawiera proponowane indeksy do Captum. Domyślnie
wybiera po jednym błędzie z czterech najczęstszych kierunków pomyłek i dwa
trafienia z różnych klas, jeśli są dostępne. Listę indeksów można edytować na
podstawie `predictions.csv`.

### Próba Layer GradCAM dla wariantu D

```bash
uv sync --locked --extra interpretability
uv run --offline --no-sync lista5 transfer_gradcam KATALOG_D/best_model.pt --device=cpu
```

Próba wybiera z zapisanego podziału walidacyjnego dwie pomyłki z różnych par
klas i jedno trafienie. Używa logitu przewidzianej klasy i wyjścia
`extractor.layer4`. Zapisuje planszę PNG, surowe mapy 7×7, mapy powiększone
do 224×224 oraz indeksy i etykiety obrazów.

Po oficjalnym teście można przekazać
`--samples-file=KATALOG_TESTU/attribution_samples.json`, aby użyć wybranych
obrazów testowych. Można też powtórzyć próbę na tych samych obrazach
walidacyjnych, wskazując plik `samples.json` z poprzedniego uruchomienia.

### Porównanie trzech metod Captum

```bash
uv run --offline --no-sync lista5 transfer_attribution KATALOG_D/best_model.pt \
  --samples-file=KATALOG_PRÓBEK/attribution_samples.json --device=cpu
```

Plik próbek zawiera `validation_indices` albo `test_indices`. Program analizuje
logit klasy przewidzianej na pełnym obrazie i zapisuje plansze PNG, surowe
mapy w `attribution_maps.npz` oraz parametry metod w `attribution.json`.
Pomyłki i trafienia trafiają na osobne plansze z maksymalnie czterema obrazami.
Saliency pokazuje średnią z bezwzględnych gradientów w kanałach RGB, ze
skalą przyciętą do 99. percentyla. Layer GradCAM korzysta z `extractor.layer4`.
Occlusion używa okna 45×45, kroku 22 i zera w przestrzeni znormalizowanej.
Czerwień oznacza spadek logitu po zasłonięciu, a niebieski jego wzrost.
Każda mapa jest skalowana osobno do wyświetlenia.

`occlusion_control.csv` porównuje spadek logitu po zasłonięciu obszaru o
najwyższej średniej GradCAM oraz rozłącznego obszaru o najniższej średniej.
Dodatni spadek oznacza osłabienie logitu pierwotnej predykcji.
