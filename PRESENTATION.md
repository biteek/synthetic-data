# Schemat Decyzji Projektowych

**Projekt:** Syntetyczne dane z modeli dyfuzyjnych w klasyfikacji rzadkiej rasy kota Egyptian Mau  
**Autor:** Bartłomiej Cichy  
**Slajdy prezentacji (PDF):** [`presentation_slides.pdf`](presentation_slides.pdf)  
**Dziennik eksperymentów:** [`EXPERIMENTS.md`](EXPERIMENTS.md) | **Raport techniczny:** [`report.pdf`](report.pdf)

---

## Przegląd Procesu Decyzyjnego

Praca nad projektem przebiegała w **6 powiązanych cyklach decyzyjnych**, w których wynik każdego eksperymentu (zarówno pozytywny, jak i negatywny) definiował problem badawczy kolejnego etapu według schematu:

> **Problem → Rozważane rozwiązania → Decyzja i jej uzasadnienie → Wynik → Wniosek**

![Schemat Decyzji Projektowych](evidence/decision_flowchart.png)

---

## Protokół Eksperymentalny

- **Dane (`Oxford-IIIT Pet`, 8 ras kotów):** `70` zdjęć treningowych dla 7 ras większościowych oraz **`15` zdjęć dla Egyptian Mau**. Stały budżet każdej metody wynosi **`+55` przykładów** (wyrównanie do `70` zdjęć na rasę).
- **Ewaluacja:** Klasyfikator `EfficientNet-B0` (8 epok, **5 seedów `0–4`** na każdy eksperyment; łącznie **25 przebiegów = 125 wytrenowanych modeli**). Wszystkie wybory parametrów i pul podejmowano wyłącznie na zbiorze walidacyjnym (`160` zdjęć) oraz na podstawie inspekcji arkuszy stykowych (`contact-sheet.jpg`). Zbiór testowy (`240` zdjęć) uruchamiano jednokrotnie dla zamrożonych modeli wybranych na końcu każdego etapu.

---

## Cykl 1 (Meeting 1): Diagnoza klasycznej augmentacji i sufit 15 zdjęć

- **Problem:**
  1. Na niezbalansowanych danych (`m1-real`) recall klasy Egyptian Mau wynosi **`48.0% ± 7.6%`** na walidacji i **`50.7% ± 8.0%`** na teście (`74/150` błędów: model myli Mau głównie z cętkowanym **Bengalem [45]** i srebrzystym **Russian Blue [25]**).
  2. Pierwsza wersja klasycznej augmentacji (`m1-augment`, v1: `RandomRotation(15)`, `RandomPerspective(0.2)`, `ColorJitter(..., hue=0.05)`) przyniosła śladowy efekt ponad zwykłe powielanie zdjęć (`m1-oversample`): `69.0%` vs `67.0%` na walidacji (`+2.0 pp`, wewnątrz odchylenia `±6.5%`) oraz praktycznie identyczne Macro-F1 na teście (`0.8789` vs `0.8798`).
- **Rozważane rozwiązania:**
  - *Opcja A:* Poprzestać na pierwszej wersji `m1-augment` i od razu przejść do generacji syntetycznej.
  - *Opcja B:* Przeanalizować potok transformacji w [`src/synthdata/train.py`](src/synthdata/train.py), zidentyfikować przyczynę braku poprawy i zaprojektować poprawiony wariant `m1-augment-v2`.
- **Decyzja i jej uzasadnienie:**
  Wybrano **Opcję B**. Analiza `train.py` wykazała, że pętla treningowa nakłada `TRAIN_TRANSFORM` (`RandomResizedCrop(0.75–1.0)`, `RandomHorizontalFlip`, `ColorJitter(0.15)`) na wszystkie metody, w tym na `m1-oversample`. Wariant `m1-augment` v1 dokładał więc drugi `ColorJitter` ze zmianą odcienia `hue=0.05` (co zaburzało barwę srebrnego/brązowego umaszczenia Mau względem Bengala i Russian Blue) oraz generował czarne narożniki (`fill=0`) przy obrocie i perspektywie.
  W [`src/synthdata/balance.py`](src/synthdata/balance.py) wprowadzono `m1-augment-v2`: usunięto zmianę `hue`, zastosowano `RandomAffine` z neutralnym wypełnieniem `fill=128` (`±20°`, przesunięcie `8%`, skala `0.85–1.15`, shear `8°`) oraz transformacje optyczne (`RandomAutocontrast`, `RandomAdjustSharpness`, `GaussianBlur`). Ponieważ `m1-augment` (v1) został już wcześniej oceniony na zbiorze testowym, `m1-augment-v2` zweryfikowano wyłącznie na zbiorze walidacyjnym, aby nie wybierać wariantu pod test.
- **Wynik:**
  - Recall walidacyjny wzrósł z `67.0%` (`oversample`) i `69.0%` (`v1`) do **`72.0% ± 2.7%`** (`v2`), a Macro-F1 osiągnęło **`0.8953 ± 0.0073`**.
  - Odchylenie standardowe między seedami spadło ponad dwukrotnie (`6.5% → 2.7%`).
  - Wykresy: [`evidence/m1_mau_recall.png`](evidence/m1_mau_recall.png), [`evidence/m1_mau_misclassifications.png`](evidence/m1_mau_misclassifications.png).
- **Wniosek:**
  Wyeliminowanie konfliktu transformacji ustabilizowało trening, jednak klasyczna augmentacja zatrzymuje się w okolicach **~72%**, ponieważ przekształcenia afiniczne operują cały czas na tych samych 15 kotach i ich pierwotnych pozach. Przełamanie tego ograniczenia wymaga wygenerowania nowych osobników (Meeting 2).

---

## Cykl 2 (Meeting 2A): Projektowanie promptów Text-to-Image i wyciek cech innych ras

- **Problem:**
  Jak opisać rasę Egyptian Mau dla modelu Stable Diffusion 1.5 (`t2i`), aby uzyskać zróżnicowane scenerie oraz naturalne odmiany umaszczenia bez zawężenia generacji do jednego szablonu?
- **Rozważane rozwiązania:**
  - *Opcja A (`pool-mau-basic` / `exp-synthetic-basic`):* Pojedynczy prosty prompt `"a photo of an Egyptian Mau cat"`.
  - *Opcja B (`m2-base`):* Zestaw **4 rozbudowanych promptów** opisujących odmiany barwne oraz różne środowiska (wnętrza i plener):
    1. `"a candid photograph of a silver Egyptian Mau cat with small dark spots and green eyes sitting on a wooden floor indoors, natural window light"`
    2. `"a photo of a bronze spotted Egyptian Mau cat standing on grass in a sunlit garden, full body"`
    3. `"a portrait photograph of a silver tabby Egyptian Mau cat with gooseberry green eyes resting on a sofa, shallow depth of field"`
    4. `"a realistic photo of an Egyptian Mau cat with a spotted grey coat lounging on a windowsill, soft daylight"`
- **Decyzja i jej uzasadnienie:**
  Przyjęto zestaw 4 zróżnicowanych promptów (`m2-base`) jako bazę do dalszych eksperymentów jednoczynnikowych (zakładając lepsze pokrycie warunków oświetleniowych i teł), porównując go na walidacji z pojedynczym prostym promptem przy tych samych ustawieniach samplera (`guidance=7.5`, `steps=30`, `scheduler=dpm`).
- **Wynik:**
  - Oba podejścia wyraźnie pokonały bazy z Meetingu 1 (`+9–10 pp` nad `m1-augment`), ale **4 rozbudowane prompty uzyskały minimalnie niższy wynik niż 1 prosty prompt**: `78.0% ± 5.7%` (F1 `0.9032`) dla `m2-base` wobec **`79.0% ± 4.2%`** (F1 `0.9060`) dla `exp-synthetic-basic`.
  - Inspekcja arkuszy stykowych ([`pools/m2-base/contact-sheet.jpg`](pools/m2-base/contact-sheet.jpg), [`evidence/m2_failure_examples.png`](evidence/m2_failure_examples.png)) wskazała bezpośrednią przyczynę:
    - Określenie **`"bronze spotted"`** aktywowało w SD 1.5 silniejsze skojarzenie z popularniejszym kotem bengalskim, generując duże **rozety lamparta** zamiast drobnych cętek (`m2-base-0001`, `#13`, `#17`, `#21`).
    - Określenie **`"silver tabby"`** powodowało generowanie ciągłych **pasów pręgowanych/zebry** zamiast cętek (`m2-base-0018`, `#2`).
- **Wniosek:**
  W modelach trenowanych na danych internetowych rzadka rasa ustępuje silniejszym słowom kluczowym (`"bronze"`, `"tabby"`). Zgodnie z zasadą zmiany jednego parametru naraz zachowano bazę `m2-base` do badania parametrów próbkowania, odnotowując źródło potencjalnych pomyłek na linii Mau–Bengal.

---

## Cykl 3 (Meeting 2B): Jakość wizualna a użyteczność dla CNN oraz rozstrzygnięcie remisu 82.0%

- **Problem:**
  1. Które parametry próbkowania SD 1.5 (`steps`, `guidance`, `scheduler`) realnie poprawiają klasyfikator?
  2. Dwie pule o skrajnie różnej charakterystyce — **`m2-guidance-2`** oraz **`m2-scheduler-ddim`** — uzyskały identyczny, najwyższy wynik walidacyjny **`82.0%` Egyptian Mau recall**. Którą z nich wybrać do ewaluacji testowej?
- **Rozważane rozwiązania:**
  - Jednowymiarowe przebiegi względem `m2-base`:
    - *Liczba kroków:* `steps ∈ {5, 10, 30}` (`m2-steps-5`, `m2-steps-10`, `m2-base`).
    - *Skala CFG:* `guidance ∈ {2, 7.5, 15}` (`m2-guidance-2`, `m2-base`, `m2-guidance-15`).
    - *Sampler:* `scheduler ∈ {dpm, euler, ddim}` (`m2-base`, `m2-scheduler-euler`, `m2-scheduler-ddim`).
  - Przy rozstrzygnięciu remisu `82.0%`: analiza wpływu nowej puli na **pozostałe 7 ras (Macro-F1 oraz recall klasy Bengal)** w połączeniu z oceną artefaktów na arkuszach stykowych.
- **Decyzja i jej uzasadnienie:**
  1. **Rozbieżność między estetyką obrazu a zyskiem klasyfikatora:**
     - Przy `steps=5` obrazy wykazują poważne deformacje anatomiczne (brak głów, neonowe przebarwienia, zlane sylwetki: `m2-steps-5-0015`, `0017`), lecz mimo to dają **`79.0%`** recallu — sieć konwolucyjna wykorzystuje głównie lokalną teksturę cętkowanego futra.
     - Z kolei `guidance=15` generuje najbardziej wyraziste dla oka obrazy, ale osiąga **najsłabszy wynik spośród wszystkich pul T2I (`75.0%` recall, `0.8968` F1)**. Nadmierny kontrast CGI oddala obrazy od naturalnych fotografii z Oxford-Pet, a token `"Egyptian"` wywołuje dosłowne artefakty kontekstowe, takie jak **piramidy za oknem** (`m2-guidance-15-0003`).
  2. **Wybór między `m2-guidance-2` a `m2-scheduler-ddim`:**
     - Analiza wyników per rasa ([`evidence/m2_sweeps.png`](evidence/m2_sweeps.png), panel B) ujawniła, że `m2-guidance-2` uzyskuje `82.0%` dla Mau kosztem **spadku recallu klasy Bengal z `83.0%` do `77.0%` (`-6.0 pp`)**, obniżając Macro-F1 do `0.9007`. Słabe trzymanie się promptu przy `CFG=2` wprowadziło do treningu koty innych ras (długowłose, brązowe, pręgowane — np. `m2-guidance-2-0016`), co nadmiernie rozszerzyło granicę decyzyjną Mau.
     - Pula **`m2-scheduler-ddim`** osiągnęła **`82.0%` Mau recall** bez degradacji pozostałych klas (Bengal `82.0%`, Russian Blue `100%`, najwyższe Macro-F1 w całym projekcie: **`0.9083 ± 0.0095`**). Pojedynczy czarny obraz zablokowany przez filtr bezpieczeństwa (`m2-scheduler-ddim-0072`, `1/110`) jest automatycznie pomijany na podstawie statusu `safety_blocked` w `manifest.jsonl`.
     - **Decyzja:** Wybrano **`m2-scheduler-ddim`** do ewaluacji testowej oraz przeniesiono scheduler `ddim` do eksperymentów w Meetingu 3 i 4.
- **Wynik:**
  - Na zbiorze testowym ([`evidence/m2_test_vs_baselines.png`](evidence/m2_test_vs_baselines.png)) `m2-scheduler-ddim` uzyskał **`77.3% ± 2.8%` Mau recall** (`+26.7 pp` nad `m1-real`, **`+8.7 pp` nad `m1-oversample`**, **`+6.7 pp` nad `m1-augment`**) oraz **`0.8951 ± 0.0102` Macro-F1**, zmniejszając wariancję między seedami o połowę (`±2.8%` vs `±5.5%`).
  - Liczba pomyłek z **Russian Blue spadła o połowę (`16 → 8`)**, natomiast liczba pomyłek z **Bengalem pozostała na poziomie `21`** (skutek frazy `"bronze spotted"`).
- **Wniosek:**
  Wybór puli wyłącznie po recallu klasy mniejszościowej lub wrażeniu wizualnym prowadziłby do błędnej decyzji; kontrola Macro-F1 uchroniła model przed utratą precyzji na Bengalu. Utrzymujące się 21 pomyłek Mau–Bengal uzasadniło sprawdzenie w Meetingu 3, czy warunkowanie generacji prawdziwymi zdjęciami treningowymi pozwoli wierniej odwzorować wzór cętek.

---

## Cykl 4 (Meeting 3): Warunkowanie zdjęciami treningowymi (`img2img` oraz `IP-Adapter`)

- **Problem:**
  Czy generacja oparta na 15 prawdziwych zdjęciach treningowych Egyptian Mau poprawi wierność umaszczenia (zmniejszając pomyłki z Bengalem), i w jakiej odległości od zdjęć źródłowych leży optimum dla klasyfikatora?
- **Rozważane rozwiązania:**
  Dwa mechanizmy warunkowania obrazem (z zachowaniem `scheduler=ddim` oraz 4 promptów z Meetingu 2, po 110 obrazów generowanych cyklicznie z 15 zdjęć treningowych):
  1. **`img2img` (zaszumianie reprezentacji latent zdjęcia):** `strength ∈ {0.3, 0.5, 0.7, 0.9}` (`9, 15, 21, 27` kroków odszumiania).
  2. **`IP-Adapter` (warunkowanie embeddingiem obrazu CLIP):** `ip_adapter_scale ∈ {0.3, 0.5, 0.7, 1.0}` (`30` kroków od szumu).
- **Decyzja i jej uzasadnienie:**
  Przeprowadzono pełne 4-punktowe badania obu parametrów, porównano wygenerowane obrazy ze zdjęciami źródłowymi ([`evidence/m3_proximity_grid.png`](evidence/m3_proximity_grid.png)) i wybrano najlepsze warianty walidacyjne obu metod do weryfikacji testowej: **`m3-strength-0.9`** (`78.0%` val) oraz **`m3-ip-0.3`** (`74.0%` val) — w obu przypadkach ustawienia najsłabiej wiążące generację z oryginałem.
- **Wynik:**
  - Obie krzywe walidacyjne ([`evidence/m3_sweeps.png`](evidence/m3_sweeps.png)) wykazały tę samą zależność:
    - W `img2img` wynik **rośnie wraz z oddalaniem się od oryginału**: `72.0%` (`0.3`) → `76.0%` (`0.5`) → `77.0%` (`0.7`) → **`78.0%`** (`0.9`). Przy niskim `strength` (`0.3–0.5`) model powiela identyczny kadr, gładkie tła studyjne, a nawet **znaki wodne fotografów (`©Chanan` w `m3-strength-0.3-0005`, `Helms` w `#2`/`#17`)**.
    - W `IP-Adapter` wynik **spada wraz ze wzrostem siły obrazu referencyjnego**: **`74.0%`** (`0.3`) → `73.0%` (`0.5`) → `71.0%` (`0.7`) → `71.0%` (`1.0`, przy `3/110` blokadach NSFW). Wysoka skala (`0.7–1.0`) tłumi scenerię z promptu i sprowadza generację z powrotem do sztywnych profili studyjnych (`m3-ip-1.0-0019`).
  - Na zbiorze testowym ([`evidence/m3_test_vs_m1_m2.png`](evidence/m3_test_vs_m1_m2.png)): `m3-strength-0.9` osiągnął **`76.0% ± 2.8%`** (F1 `0.8917`), a `m3-ip-0.3` **`75.3% ± 3.0%`** (F1 `0.8864`). Błędy Bengala spadły nieznacznie (`21 → 19`), ale oba podejścia ustąpiły czystemu T2I z Meetingu 2 (`77.3%`, F1 `0.8951`).
- **Wniosek:**
  Silne kotwiczenie w 15 zdjęciach treningowych zawęża zmienność póz i kadrów. Wynik ten postawił pytanie rozstrzygające dla Meetingu 4: czy głównym ograniczeniem tych 15 zdjęć były ich studyjne tła, czy sama niewielka liczba kotów i póz?

---

## Cykl 5 (Meeting 4): Edycja zdjęć treningowych — nowe koty czy nowe tła?

- **Problem:**
  Czy zachowanie oryginalnych pikseli prawdziwych kotów przy jednoczesnej wymianie samego tła (`inpaint`) lub rozszerzeniu kadru (`outpaint`) wystarczy do uzyskania wyników porównywalnych z generacją nowych kotów w T2I?
- **Rozważane rozwiązania:**
  1. **Inpainting tła (`--mode inpaint`, `scheduler=ddim`, 14 zdjęć źródłowych — `Egyptian_Mau_165` pominięte automatycznie z powodu pustej maski kota w adnotacji trimap):**
     - `m4-background-one`: **1 stałe tło** (*drewniana ławka w parku z jesiennymi liśćmi*) — eksperyment kontrolny badający podatność na uczenie skrótów (shortcut learning).
     - `m4-backgrounds`: **6 zróżnicowanych teł** domowych i plenerowych (podłoga, trawa, sofa, parapet, dywan, taras).
  2. **Outpainting (`--mode outpaint`, `scheduler=ddim`, 15 zdjęć źródłowych, 6 scen):**
     - Badanie skali oddalenia kadru: `1.25x` (`m4-outpaint-1.25`), `1.5x` (`m4-outpaint-1.5`), `2.0x` (`m4-outpaint-2.0`).
- **Decyzja i jej uzasadnienie:**
  Porównano wariant 1-scenowy z 6-scenowym, aby wyizolować efekt korelacji tła z etykietą klasy, oraz przebadano wpływ skali obiektu w wycinku `224×224`. Do testu wybrano najlepsze konfiguracje walidacyjne obu trybów: **`m4-backgrounds`** (`71.0%` val) i **`m4-outpaint-1.25`** (`67.0%` val).
- **Wynik ([`evidence/m4_val_comparison.png`](evidence/m4_val_comparison.png), [`evidence/m4_failure_examples.png`](evidence/m4_failure_examples.png)):**
  1. **Efekt skrótu pojedynczego tła (`m4-background-one`):** Recall walidacyjny wyniósł jedynie **`67.0%`** (poziom zwykłego oversamplingu), przy spadku Macro-F1 z `0.8905` do `0.8788` — model powiązał pomarańczowe liście z etykietą Egyptian Mau. Zastosowanie 6 różnych teł (`m4-backgrounds`) wyeliminowało ten skrót i podniosło recall do `71.0%` val / **`73.3% ± 5.3%` test**, jednak Macro-F1 na teście (`0.8761`) pozostało niższe niż dla zwykłego oversamplingu (`0.8798`). Na trudnych kadrach model domalowywał **drugi cętkowany tułów** (`m4-backgrounds-0007`) lub przenosił monochromatyczną tonację kota na otoczenie (`0018`).
  2. **Regresja w trybie outpainting:** Recall walidacyjny spadał monotonicznie ze skalą (`67.0% → 65.0% → 62.0%`), a na zbiorze testowym `m4-outpaint-1.25` uzyskał **`66.7% ± 4.7%`** — **o `2.0 pp` mniej niż oversampling (`68.7%`) i o `4.0 pp` mniej niż klasyczna augmentacja (`70.7%`)**. Pomniejszenie zdjęcia zredukowało liczbę pikseli cętek w oknie `224×224`, a wokół gładkich portretów studyjnych model SD Inpainting domalowywał **ozdobne ramki obrazów** (`m4-outpaint-1.25-0004`, `m4-outpaint-2.0-0007`).
- **Wniosek:**
  Wymiana samego otoczenia wokół tych samych 14 kotów nie zastępuje syntezy nowych osobników, a pomniejszanie kota w outpaintingu pogarsza działanie klasyfikatora poniżej poziomu metod klasycznych. Sieć potrzebuje nowych kotów, póz i kątów widzenia.

---

## Cykl 6 (Final Comparison): Weryfikacja na zbiorze testowym i rekomendacja końcowa

- **Problem:**
  Czy hierarchia metod ustalona na zbiorze walidacyjnym (`160` zdjęć) utrzymuje się na niezależnym zbiorze testowym (`240` zdjęć), jak rozkładają się zyski na poszczególnych seedach i jaki jest koszt praktyczny generacji?
- **Decyzja i jej uzasadnienie:**
  Zestawiono wszystkie 8 zamrożonych przebiegów testowych z Meetings 1–4, wyznaczono sparowane różnice względem `m1-oversample` oraz `m1-augment` dla każdego z 5 seedów oraz podsumowano czasy GPU i blokady filtra NSFW z plików `manifest.jsonl`.
- **Wynik ([`evidence/final_test_comparison.png`](evidence/final_test_comparison.png)):**
  - **Kolejność metod z walidacji utrzymała się w 100% na zbiorze testowym:**
    1. **`m2-scheduler-ddim` (T2I):** `77.3% ± 2.8%` Mau recall | `0.8951` Macro-F1 (**`+8.7 pp` `[+3.3, +13.3]`** vs oversample — poprawa na **5/5 seedach**; **`+6.7 pp` `[0.0, +13.3]`** vs augment)
    2. `m3-strength-0.9` (`img2img`): `76.0% ± 2.8%` | `0.8917` F1 (`+7.3 pp` vs oversample)
    3. `m3-ip-0.3` (`IP-Adapter`): `75.3% ± 3.0%` | `0.8864` F1 (`+6.7 pp` vs oversample)
    4. `m4-backgrounds` (`inpaint 6 scen`): `73.3% ± 5.3%` | `0.8761` F1 (`+4.7 pp` vs oversample, spadek F1)
    5. `m1-augment` (klasyczna augmentacja): `70.7% ± 5.5%` | `0.8789` F1
    6. `m1-oversample` (powielanie): `68.7% ± 1.8%` | `0.8798` F1
    7. `m4-outpaint-1.25` (`outpaint`): `66.7% ± 4.7%` | `0.8745` F1 (`−2.0 pp` vs oversample)
    8. `m1-real` (niezbalansowany): `50.7% ± 8.0%` | `0.8576` F1
  - **Koszt obliczeniowy:** `5.4–6.0 minut` na pulę 110 obrazów na GPU RTX 4060 Laptop (`~3.26 GB` VRAM), przy `0–2%` odrzutów filtra NSFW (`1/110` w `m2-scheduler-ddim`).
- **Wniosek i rekomendacja:**
  Rekomendowane jest **zastosowanie (USE) nieuwarunkowanej generacji Text-to-Image (`m2-scheduler-ddim`) połączonej z korektą promptów** — usunięciem określeń `"bronze"` oraz `"tabby"` i dodaniem `"rosettes, marbled pattern, stripes"` do negative promptu w celu redukcji pozostałych 21 pomyłek z klasą Bengal.

---

## Zestawienie Zbiorcze: Co Pomogło vs. Co Nie Przyniosło Efektu

| Eksperyment / Zmiana | Wpływ na Recall Mau / Macro-F1 | Wyjaśnienie przyczynowe |
| :--- | :--- | :--- |
| **Oversampling (`m1-oversample`)** | **Wyraźna poprawa** (`50.7% → 68.7%` test) | Wyrównanie udziału klasy mniejszościowej w funkcji straty (`15 → 70` próbek). |
| **`m1-augment` v1 (`hue=0.05`, `fill=0`)** | **Brak istotnego efektu** (`+2.0 pp` nad oversample) | Podwójny `ColorJitter` z przesunięciem odcienia `hue` oraz czarne narożniki po rotacji. |
| **`m1-augment-v2` (`fill=128`, bez `hue`)** | **Umiarkowana poprawa** (`69% → 72%` val, SD `6.5% → 2.7%`) | Usunięcie artefaktów barwnych i brzegowych; sufit wynikający z powielania tych samych 15 kotów. |
| **4 rozbudowane prompty vs 1 prosty** | **Brak poprawy** (`78.0%` vs `79.0%` val) | Słowa `"bronze"` i `"tabby"` wywołały w SD 1.5 rozety Bengala (`#0001`) oraz pasy zebry (`#0018`). |
| **Wysoka skala `CFG=15`** | **Pogorszenie** (`78.0% → 75.0%` val) | Przesycony kontrast CGI zwiększył lukę domenową; token `"Egyptian"` wywołał piramidy w tle (`#0003`). |
| **Niska skala `CFG=2`** | **Ukryta degradacja** (`82%` Mau, ale Bengal `-6 pp`) | Dryf rasy (długowłose/brązowe koty `#0016`) poszerzył klasę Mau kosztem precyzji na Bengalu. |
| **Sampler `DDIM` (`CFG=7.5, 30 kroków`)** | **Najlepszy wynik** (`82.0%` val, **`77.3%` test**, F1 **`0.8951`**) | Nowe pozy i osobniki bez degradacji klas sąsiednich; spadek pomyłek z Russian Blue o połowę (`16 → 8`). |
| **Bliskie warunkowanie (`img2img 0.3`, `IP 1.0`)** | **Słabszy efekt** (`72%` / `71%` val vs `82%` T2I) | Powielanie 15 studyjnych kadrów, teł i znaków wodnych (`©Chanan`), ograniczające zmienność póz. |
| **Inpainting na 1 stałym tle (`m4-background-one`)** | **Brak efektu** (`67.0%` val, spadek F1 do `0.8788`) | Wyuczenie skrótu tła (skojarzenie jesiennych liści z klasą Egyptian Mau). |
| **Inpainting na 6 tłach (`m4-backgrounds`)** | **Częściowa poprawa** (`71.0%` val / `73.3%` test, F1 `0.8761`) | Usunięcie skrótu pojedynczego tła, ale brak nowych póz i osobników ogranicza wynik końcowy. |
| **Outpainting `1.25x–2.0x`** | **Regresja** (`66.7%` test — poniżej oversamplingu) | Mniejszy udział pikseli kota w oknie `224×224` oraz artefakty ramek obrazów wokół zdjęć studyjnych (`#0004`, `#0007`). |
