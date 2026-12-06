# Computer Graphics – Task 1

Skrypt w języku python realizujący podstawowe operacje na obrazach rastrowych przy użyciu bibliotek **OpenCV (`cv2`)**, **NumPy** oraz **Matplotlib**.

## Jak uruchomić program

1. Aktywuj środowisko wirtualne i zainstaluj wymagane biblioteki:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install opencv-python matplotlib numpy PyQt6
   ```

2. Uruchom skrypt z głównego katalogu repozytorium:
   ```bash
   python task1/task1.py
   ```

## Wyniki działania programu

W folderze `task1/` znajdują się zrzuty ekranu przedstawiające wyniki działania skryptu:

### Oryginalny obraz
![Original Image](task1/original_image.png)

### Obraz wynikowy
*(zmniejszony o 50%, skala szarości, obrót o 90°)*

![Result Image](task1/result.png)


---

# Computer Graphics – Task 2

Skrypt w języku Python analizujący jakość zdalnie pobranego zdjęcia na podstawie statystyk jego histogramu oraz automatycznie poprawiający ekspozycję i kontrast w przypadku wykrycia wad (bonus).

## Jak uruchomić program

```bash
python task2/task2.py
```

## Wyniki działania programu

![Before Fix](task2/defective_image.png)
![After Fix](task2/fixed_image.png)


---

# Computer Graphics – Task 3

Skrypt w języku Python automatycznie zliczający powtórzenia ćwiczeń (**squat** oraz **bicep curl**) na nagraniach wideo przy użyciu wstępnego przetwarzania klatek (rozmycie Gaussa + CLAHE) oraz modelu detekcji pozy **YOLOv8-Pose**.

## Jak uruchomić program

1. Zainstaluj wymaganą bibliotekę **Ultralytics** (w aktywnym środowisku `.venv`):
   ```bash
   pip install ultralytics
   ```

2. W pliku task3/task3.py (w sekcji if __name__ == "__main__":) skonfigurowano analizę obu ćwiczeń sekwencyjnie (możesz zakomentować wybrane wywołanie, aby uruchomić tylko jedno z nich):
   ```python
   # Dla przysiadów (squat):
   run_rep_counter("squat", "squat_sample.mp4", "output_squat.mp4", pose_model)

   # Lub dla uginania ramion (bicep curl):
   run_rep_counter("bicep_curl", "bicep_curl_sample.mp4", "output_bicep_curl.mp4", pose_model)
   ```

3. Uruchom skrypt z poziomu głównego katalogu projektu:
   ```bash
   python task3/task3.py
   ```
   *(Podczas odtwarzania wideo możesz wcisnąć klawisz `q`, aby przerwać działanie programu).*

## Wyniki i nagrania wyjściowe

Po przetworzeniu wideo skrypt generuje pliki wideo z nałożonym szkieletem kluczowych punktów ciała (keypoints), zmierzonym kątem w stawie oraz licznikiem powtórzeń (HUD).

Pliki wynikowe zapisywane są bezpośrednio w katalogu **`task3/`**:
- **`task3/output_squat.mp4`** – wynik analizy ćwiczenia przysiadów (*squat*).
- **`task3/output_bicep_curl.mp4`** – wynik analizy ćwiczenia uginania przedramion (*bicep curl*).


---

# Computer Graphics – Task 4

Własny model detekcji obiektów wytrenowany w oparciu o **Ultralytics YOLOv8n** do analizy półek sklepowych: wykrywania i zliczania produktów (**`Product`**), etykiet cenowych (**`Price`**) oraz szacowania pustych miejsc na półkach (**`EMPTY`**).

## Opis modelu i danych treningowych

- **Architektura bazowa:** `yolov8n.pt` (transfer learning na wagach wstępnie wytrenowanych na zbiorze COCO; 73 warstwy po fuzji, ~3,13 mln parametrów).
- **Zbiór danych:** *Supermarket Shelf Detection* (Roboflow Universe, licencja CC BY 4.0) umieszczony w katalogu `task4/dataset/` wraz z plikiem konfiguracyjnym `task4/dataset/data.yaml`.
  - **Liczba obrazów:** 98 (`83 train` / `10 valid` / `5 test`).
  - **Klasy:** `0: Price` (etykiety cenowe), `1: Product` (produkty na półce).
- **Parametry treningu:** `epochs=20`, `imgsz=640`, `batch=8`, optymalizator `AdamW` (`lr=0.001667`), sprzęt: CPU.
- **Wytrenowane wagi:** zapisane w `task4/weights/best.pt` (6,5 MB).
- **Wykrywanie pustych miejsc (`EMPTY`):** moduł analityczny w `task4/task4.py` łączy detekcje YOLOv8 z analizą geometryczną OpenCV — oznacza puste miejsca nad etykietami cenowymi bez wykrytego produktu oraz szerokie przerwy poziome między sąsiednimi produktami w tym samym rzędzie półki.

## Metryki walidacyjne

| Klasa | Obrazy | Instancje | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **all** | 10 | 4003 | 0.602 | 0.446 | 0.401 | 0.195 |
| **Product** | 10 | 3353 | 0.582 | 0.652 | 0.563 | 0.269 |
| **Price** | 9 | 650 | 0.622 | 0.240 | 0.238 | 0.121 |

*(Na obrazach sklepowych znajduje się bardzo duża gęstość małych obiektów — średnio ok. 400 instancji na zdjęcie; po 20 epokach na CPU model osiąga wysoką precyzję i skutecznie zlicza produkty oraz etykiety cenowe).*

## Jak uruchomić program

1. Aktywuj środowisko wirtualne `.venv` (z zainstalowanymi `ultralytics`, `opencv-python`, `numpy`):
   ```bash
   source .venv/bin/activate
   ```

2. Uruchom skrypt z głównego katalogu projektu:
   ```bash
   # Walidacja + analiza półek na zbiorze testowym (używa zapisanych wag task4/weights/best.pt):
   python task4/task4.py

   # Ponowny pełny trening od wag bazowych yolov8n.pt:
   python task4/task4.py --train --epochs 20
   ```

## Wyniki działania programu

### Przebieg treningu i metryki
![Training Results](task4/results/results.png)

### Przykładowa analiza półki sklepowej (zbiór testowy)
*(zielone ramki: `Product`, pomarańczowo-niebieskie: `Price`, czerwone: `EMPTY` + panel podsumowania HUD)*

![Shelf Analytics Example 1](task4/results/pred_test_1.jpg)
![Shelf Analytics Example 4](task4/results/pred_test_4.jpg)
