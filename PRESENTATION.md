# Schemat Decyzji Projektowych — Prezentacja i Skrypt Wystąpienia

**Tytuł:** Syntetyczne dane z modeli dyfuzyjnych w klasyfikacji rzadkiej rasy kota Egyptian Mau  
**Autor:** Bartłomiej Cichy  
**Gotowe slajdy do wyświetlenia (16:9 PDF):** [`presentation_slides.pdf`](presentation_slides.pdf)  
**Pełny dziennik eksperymentów:** [`EXPERIMENTS.md`](EXPERIMENTS.md) | **Raport techniczny:** [`report.pdf`](report.pdf)

---

## Mapa Całego Procesu Decyzyjnego

Zgodnie z wytycznymi prowadzącego cała prezentacja jest uporządkowana w **6 powiązanych cykli decyzyjnych**, w których wniosek z każdego etapu (w tym z nieudanych prób!) bezpośrednio motywuje problem kolejnego etapu według schematu:

> **Problem → Rozważane rozwiązania → Decyzja i jej uzasadnienie → Wynik → Wniosek**

![Schemat Decyzji Projektowych](evidence/decision_flowchart.png)

---

## Kontekst Stałego Protokołu (30 sekund na wstępie)

- **Dane (`Oxford-IIIT Pet`, 8 ras kotów):** `70` zdjęć treningowych dla 7 ras większościowych, tylko **`15` zdjęć dla Egyptian Mau**. Stały budżet każdej metody: **`+55` przykładów** (wyrównanie do `70`/rasę).
- **Rygor ewaluacji:** Klasyfikator `EfficientNet-B0` (8 epok, **5 seedów `0–4`** na każdy eksperyment; w sumie wytrenowano **25 przebiegów = 125 modeli**). Wszystkie decyzje podejmowano **wyłącznie na zbiorze walidacyjnym (`160` zdjęć)** oraz na podstawie inspekcji arkuszy stykowych (`contact-sheet.jpg`). Zbiór testowy (`240` zdjęć) uruchamiano **tylko raz** dla zamrożonych zwycięzców każdego etapu.

---

## Cykl Decyzyjny 1 (Meeting 1): Dlaczego pierwsza augmentacja nie zadziałała i gdzie leży sufit 15 zdjęć?

- **Problem:**
  1. Na niezbalansowanych danych (`m1-real`) recall Egyptian Mau wynosi zaledwie **`48.0% ± 7.6%`** na walidacji i **`50.7% ± 8.0%`** na teście (`74/150` błędów: model myli Mau głównie z cętkowanym **Bengalem [45 razy]** i srebrzystym **Russian Blue [25 razy]**).
  2. Co zaskakujące, moja pierwsza wersja klasycznej augmentacji (`m1-augment`, v1: `RandomRotation(15)`, `RandomPerspective(0.2)`, `ColorJitter(..., hue=0.05)`) dała **niemal zerowy efekt** ponad zwykłe powielanie tych samych zdjęć (`m1-oversample`): `69.0%` vs `67.0%` na walidacji (`+2.0 pp`, głęboko wewnątrz odchylenia `±6.5%`), a na teście identyczne Macro-F1 (`0.8789` vs `0.8798`).
- **Rozważane rozwiązania:**
  - *Opcja A:* Uznać od razu, że klasyczna augmentacja nic nie wnosi i przejść do modeli dyfuzyjnych.
  - *Opcja B:* Zbadać dokładny przepływ danych w [`src/synthdata/train.py`](src/synthdata/train.py), zdiagnozować przyczynę braku poprawy i zaprojektować poprawioną transformację `m1-augment-v2`.
- **Decyzja i jej uzasadnienie:**
  Wybrałem **Opcję B**. Inspekcja kodu `train.py` ujawniła kluczowy szczegół: pętla treningowa **już nakłada** `TRAIN_TRANSFORM` (`RandomResizedCrop(0.75–1.0)`, `RandomHorizontalFlip`, `ColorJitter(0.15)`) na *wszystkie* metody — także na `m1-oversample`! Moje `m1-augment` v1 nakładało więc **drugi, skumulowany `ColorJitter` ze zmianą odcienia `hue=0.05`** (co przesuwało srebrne/brązowe umaszczenie Mau w stronę Bengala i Abyssiniana) oraz zostawiało **czarne trójkątne rogi (`fill=0`)** przy obrocie i perspektywie.
  Przebudowałem [`balance.py`](src/synthdata/balance.py) do wersji `m1-augment-v2`: usunąłem zmianę `hue`, wprowadziłem `RandomAffine` z neutralnym szarym wypełnieniem `fill=128` (`±20°`, przesunięcie `8%`, skala `0.85–1.15`, shear `8°`) oraz perturbacje optyczne kamery (`RandomAutocontrast`, `RandomAdjustSharpness`, `GaussianBlur`). **Ważna decyzja metodologiczna:** ponieważ `m1-augment` (v1) był już przetestowany na zbiorze testowym, `m1-augment-v2` oceniłem **wyłącznie na walidacji**, aby nie wybierać wariantu pod zbiór testowy (brak data leakage).
- **Wynik:**
  - Recall walidacyjny wzrósł z `67.0%` (`oversample`) i `69.0%` (`v1`) do **`72.0% ± 2.7%`** (`v2`), a Macro-F1 na walidacji wzrosło do **`0.8953 ± 0.0073`**.
  - Odchylenie standardowe między seedami spadło **ponad dwukrotnie** (`z 6.5% do 2.7%`).
  - Ilustracja: [`evidence/m1_mau_recall.png`](evidence/m1_mau_recall.png) oraz [`evidence/m1_mau_misclassifications.png`](evidence/m1_mau_misclassifications.png).
- **Wniosek (uzasadniający przejście do Meetingu 2):**
  Usunięcie konfliktu transformacji ustabilizowało trening, ale nawet dopracowana augmentacja zatrzymuje się na suficie **~72%**, ponieważ przekształcenia afiniczne wciąż obracają **te same 15 osobników w tych samych pozach 3D**. Aby pójść wyżej, klasyfikator musi zobaczyć nowe koty → generacja Text-to-Image.

---

## Cykl Decyzyjny 2 (Meeting 2A): Nieudana próba z bogatymi promptami — jak słowa domenowe wprowadziły cechy Bengala i zebry

- **Problem:**
  Jak opisać rasę Egyptian Mau dla Stable Diffusion 1.5 (`t2i`), aby uniknąć monotonnych obrazów i pokryć naturalne odmiany rasy (srebrną i brązową) oraz różne scenerie?
- **Rozważane rozwiązania:**
  - *Opcja A (`pool-mau-basic` / `exp-synthetic-basic`):* Jeden minimalistyczny prompt `"a photo of an Egyptian Mau cat"`.
  - *Opcja B (`m2-base`):* Cykl **4 rozbudowanych, fotograficznych promptów** opisujących odmiany i wnętrza/plener:
    1. `"a candid photograph of a silver Egyptian Mau cat with small dark spots and green eyes sitting on a wooden floor indoors, natural window light"`
    2. `"a photo of a bronze spotted Egyptian Mau cat standing on grass in a sunlit garden, full body"`
    3. `"a portrait photograph of a silver tabby Egyptian Mau cat with gooseberry green eyes resting on a sofa, shallow depth of field"`
    4. `"a realistic photo of an Egyptian Mau cat with a spotted grey coat lounging on a windowsill, soft daylight"`
- **Decyzja i jej uzasadnienie:**
  Przyjąłem **4 rozbudowane prompty (`m2-base`)** jako punkt odniesienia do kontrolowanych sweepów (zakładając, że bogatszy opis scenerii i światła zbliży rozkład do prawdziwych zdjęć z domów i ogrodów w `Oxford-IIIT Pet`), ale zestawiłem je na walidacji z prostym promptem przy identycznych pozostałych parametrach (`guidance=7.5`, `steps=30`, `scheduler=dpm`).
- **Wynik (pouczająca porażka inżynierii promptu):**
  - Obie pule wyraźnie przebiły klasyczne metody z M1 (`+9–10 pp`), **ale 4 bogate prompty wypadły minimalnie gorzej od jednego prostego promptu**: `78.0% ± 5.7%` (F1 `0.9032`) dla `m2-base` vs **`79.0% ± 4.2%`** (F1 `0.9060`) dla `exp-synthetic-basic`!
  - Inspekcja arkuszy stykowych ([`pools/m2-base/contact-sheet.jpg`](pools/m2-base/contact-sheet.jpg) oraz [`evidence/m2_failure_examples.png`](evidence/m2_failure_examples.png)) natychmiast wyjaśniła dlaczego:
    - Fraza **`"bronze spotted"`** uruchomiła w SD 1.5 silny priorytet dla znacznie popularniejszego w internecie kota bengalskiego/serwala, generując wielkie **rozety lamparta** zamiast drobnych cętek (`m2-base-0001`, `#13`, `#17`, `#21`).
    - Słowo **`"silver tabby"`** wygenerowało ciągłe **pasy zebry/tygrysa** zamiast cętek (`m2-base-0018`, `#2`).
- **Wniosek:**
  W modelach dyfuzyjnych trenowanych na danych webowych rzadka rasa przegrywa z silniejszymi słowami kluczowymi (`"bronze"`, `"tabby"`). Zgodnie z rygorem naukowym (zmiana **jednego** parametru naraz względem zamrożonego `m2-base`) nie zmieniałem promptów w trakcie sweepów Meetingu 2, ale dokładnie zidentyfikowałem przyczynę późniejszych błędów na klasie Bengal.

---

## Cykl Decyzyjny 3 (Meeting 2B): Paradoks estetyki obrazu vs użyteczności dla CNN oraz rozstrzygnięcie remisu 82.0%

- **Problem:**
  1. Które hiperparametry samplera SD 1.5 (`steps`, `guidance`, `scheduler`) faktycznie poprawiają klasyfikator?
  2. **Kluczowy dylemat decyzyjny:** Na walidacji dwie zupełnie różne pule — **`m2-guidance-2`** oraz **`m2-scheduler-ddim`** — zajęły ex aequo 1. miejsce z wynikiem **`82.0%` Egyptian Mau recall**. Którą wybrać i zabrać na zbiór testowy?
- **Rozważane rozwiązania:**
  - Sweepy jednej zmiennej od `m2-base`:
    - *Kroki odszumiania:* `steps=5` (`m2-steps-5`), `steps=10` (`m2-steps-10`), `steps=30` (`m2-base`).
    - *Siła prowadzenia promptem (CFG):* `guidance=2` (`m2-guidance-2`), `guidance=7.5` (`m2-base`), `guidance=15` (`m2-guidance-15`).
    - *Sampler:* `dpm` (`m2-base`), `euler` (`m2-scheduler-euler`), `ddim` (`m2-scheduler-ddim`).
  - Przy wyborze zwycięzcy między `m2-guidance-2` a `m2-scheduler-ddim`: porównanie wpływu obu pul na **pozostałe 7 ras (Macro-F1 oraz recall sąsiedniego Bengala)** i analiza artefaktów wizualnych.
- **Decyzja i jej uzasadnienie:**
  1. **Odrzucenie ludzkiej intuicji wizualnej:**
     - Przy `steps=5` koty na contact sheecie są bezgłowe, stopione z tłem lub mają neonowe fioletowo-zielone plamy i podwójne ogony (`m2-steps-5-0015`, `0017`), a mimo to klasyfikator osiąga **`79.0%`** recallu! Dlaczego? Pretrained CNN uczy się lokalnych statystyk tekstury cętek na futrze, a nie globalnej anatomii szkieletu.
     - Z kolei `guidance=15` wygląda dla człowieka ostro i wyraziście, ale daje **najgorszy wynik ze wszystkich pul T2I (`75.0%` recall, `0.8968` F1)**! Przesycony kontrast CGI oddala obrazy od naturalnych zdjęć telefonem/aparatem, a słowo `"Egyptian"` jest traktowane tak dosłownie, że za oknem pojawiają się **piramidy w Gizie** (`m2-guidance-15-0003`).
  2. **Rozstrzygnięcie remisu `82.0%` (`m2-guidance-2` vs `m2-scheduler-ddim`):**
     - Zajrzałem do per-breed recall na walidacji ([`evidence/m2_sweeps.png`](evidence/m2_sweeps.png), panel B). Okazało się, że `m2-guidance-2` osiąga `82.0%` dla Mau kosztem **zepsucia klasy Bengal (spadek z `83.0%` na `77.0%`, `-6.0 pp`!)**, przez co jego Macro-F1 spada do `0.9007`. Na contact sheecie `CFG=2` widać silny dryf rasy: długowłose brązowe koty ze zapadniętym pyskiem (`m2-guidance-2-0016`) i rude grzbiety (`#11`). Wrzucenie takich nie-Mau z etykietą Mau poszerzyło obszar decyzyjny Mau kosztem Bengala.
     - Natomiast **`m2-scheduler-ddim`** osiąga **`82.0%` Mau recall** przy zachowaniu pełnej precyzji na innych rasach (Bengal `82.0%`, Russian Blue `100%`, najwyższe Macro-F1 w całym projekcie: **`0.9083 ± 0.0095`**). Pojedynczy czarny obraz odrzucony przez filtr NSFW (`m2-scheduler-ddim-0072`, `1/110`) jest poprawnie oznaczony jako `safety_blocked` w `manifest.jsonl` i pomijany przez `pools.usable()`.
     - **Decyzja:** Wybieram **`m2-scheduler-ddim`** na zbiór testowy oraz przenoszę scheduler `ddim` do wszystkich eksperymentów w Meetingu 3 i 4.
- **Wynik na zbiorze testowym:**
  - **`m2-scheduler-ddim` osiąga `77.3% ± 2.8%` Mau recall** (`+26.7 pp` nad `m1-real`, **`+8.7 pp` nad `m1-oversample`**, **`+6.7 pp` nad `m1-augment`**) oraz **`0.8951 ± 0.0102` Macro-F1** przy o połowę mniejszej wariancji między seedami (`±2.8%` vs `±5.5%`).
  - Liczba pomyłek Mau z **Russian Blue spadła dokładnie o połowę (`16 → 8`)**, natomiast pomyłki z **Bengalem pozostały na poziomie `21`** (skutek promptu `"bronze spotted"`).
- **Wniosek (motywujący Meeting 3):**
  Ostra dla oka grafika (wysokie CFG) szkodzi klasyfikatorowi, a wybór modelu wyłącznie po recallu klasy mniejszościowej ukrywa szkody na klasach pokrewnych. Skoro sam tekst zostawił 21 pomyłek z Bengalem, w Meetingu 3 sprawdzamy, czy warunkowanie generacji **prawdziwymi zdjęciami Egyptian Mau** naprawi wzór cętek.

---

## Cykl Decyzyjny 4 (Meeting 3): Hipoteza warunkowania zdjęciami treningowymi — jak blisko oryginałów trzymać generację?

- **Problem:**
  Czy zakotwiczenie modelu dyfuzyjnego w 15 prawdziwych zdjęciach treningowych Egyptian Mau pozwoli wygenerować wierniejsze cętki (redukując błędy Bengala), i gdzie leży optymalny kompromis między wiernością oryginałowi a różnorodnością?
- **Rozważane rozwiązania:**
  Dwie niezależne metody warunkowania obrazem (obie z `scheduler=ddim` i tymi samymi 4 promptami z M2, po 110 obrazów cyklicznie z 15 zdjęć treningowych):
  1. **`img2img` (zaszumianie latentów oryginału):** `strength ∈ {0.3, 0.5, 0.7, 0.9}` (`9, 15, 21, 27` efektywnych kroków odszumiania).
  2. **`IP-Adapter` (wstrzykiwanie cech obrazu CLIP do cross-attention):** `ip_adapter_scale ∈ {0.3, 0.5, 0.7, 1.0}` (pełne 30 kroków od czystego szumu).
- **Decyzja i jej uzasadnienie:**
  Przeprowadziłem pełne 4-punktowe sweepy obu metod, zestawiłem te same ziarna losowe obok zdjęcia źródłowego ([`evidence/m3_proximity_grid.png`](evidence/m3_proximity_grid.png)) i zgodnie z protokołem wybrałem najlepszy wariant każdej metody na walidacji: **`m3-strength-0.9`** (`78.0%` val) oraz **`m3-ip-0.3`** (`74.0%` val) — czyli w **obu** metodach warianty **najsłabiej przywiązane do zdjęcia źródłowego**!
- **Wynik (spójne potwierdzenie z dwóch przeciwnych kierunków):**
  - Wykresy walidacji ([`evidence/m3_sweeps.png`](evidence/m3_sweeps.png)) tworzą lustrzane odbicie dowodzące tej samej reguły:
    - W `img2img` wynik **rośnie monotonicznie w miarę oddalania się od zdjęcia**: `72.0%` (`0.3`) → `76.0%` (`0.5`) → `77.0%` (`0.7`) → **`78.0%`** (`0.9`). Przy `strength=0.3` i `0.5` model tworzy niemal-kopie: ten sam kadr, to samo gładkie tło studyjne, a nawet **kopiuje znaki wodne i podpisy fotografów (`©Chanan` na `m3-strength-0.3-0005`, `Helms` na `#2`/`#17`)**!
    - W `IP-Adapter` wynik **spada monotonicznie w miarę wzmacniania wpływu zdjęcia**: **`74.0%`** (`0.3`) → `73.0%` (`0.5`) → `71.0%` (`0.7`) → `71.0%` (`1.0`, plus `3/110` blokady safety checkera). Przy `scale=0.7–1.0` obrazy tracą scenerię z promptu i zapadają się z powrotem do sztywnych, studyjnych profili na jednolitym tle (`m3-ip-1.0-0019`).
  - **Na teście ([`evidence/m3_test_vs_m1_m2.png`](evidence/m3_test_vs_m1_m2.png)):** `m3-strength-0.9` uzyskał **`76.0% ± 2.8%`** (F1 `0.8917`), a `m3-ip-0.3` **`75.3% ± 3.0%`** (F1 `0.8864`). Błędy na Bengalu faktycznie minimalnie spadły (`z 21 do 19`), ale łączny wynik przegrał z nieuwarunkowanym T2I z Meetingu 2 (`77.3%`, F1 `0.8951`), bo wzrosły pomyłki z Russian Blue (`8 → 10/11`) i Abyssinianem (`5 → 7/6`).
- **Wniosek (motywujący Meeting 4):**
  Zbyt bliskie trzymanie się 15 zdjęć treningowych (czy to pikselowo, czy przez CLIP) więzi generator w 15 istniejących pozach i studyjnych tłach. Powstaje więc pytanie rozstrzygające dla Meetingu 4: **czy problemem tych 15 zdjęć były tylko ich studyjne tła, czy sama mała liczba kotów i póz?**

---

## Cykl Decyzyjny 5 (Meeting 4): Eksperyment rozstrzygający — nowe koty czy nowe tła? Pułapka „skrótu tła” i klęska outpaintingu

- **Problem:**
  Czy klasyfikatorowi wystarczą **dokładnie te same prawdziwe koty** (100% nienaruszonych pikseli kota z maski trimap), jeśli tylko wytniemy studyjne tła i wmalujemy nowe otoczenie (`inpaint`) lub rozszerzymy kadr wokół zdjęcia (`outpaint`)?
- **Rozważane rozwiązania:**
  1. **Inpainting tła (`--mode inpaint`, `scheduler=ddim`, 14 zdjęć źródłowych — `Egyptian_Mau_165` zostało automatycznie pominięte, bo jego adnotacja w Oxford-Pet nie zawiera maski kota):**
     - `m4-background-one`: **1 stałe tło** dla wszystkich 110 obrazów (*drewniana ławka w parku z pomarańczowymi jesiennymi liśćmi*) — celowy test diagnostyczny na uczenie skrótów (shortcut learning).
     - `m4-backgrounds`: **6 zróżnicowanych, realistycznych teł** domowych i ogrodowych (drewniana podłoga, trawa w ogrodzie, beżowa sofa, kamienny parapet, dywan w salonie, płytki na tarasie).
  2. **Outpainting (`--mode outpaint`, `scheduler=ddim`, wszystkie 15 zdjęć, te same 6 scen):**
     - Sweep oddalenia kadru: `scale=1.25` (`m4-outpaint-1.25`), `scale=1.5` (`m4-outpaint-1.5`), `scale=2.0` (`m4-outpaint-2.0`).
- **Decyzja i jej uzasadnienie:**
  Zestawiłem `1 tło` vs `6 teł`, aby wydzielić wpływ różnorodności samego tła przy zamrożonych kotach, oraz wykonałem sweep skali outpaintingu, aby zbadać wpływ wielkości obiektu po przeskalowaniu do wejścia sieci (`224×224`). Na zbiór testowy wybrałem najlepsze warianty obu metod na walidacji: **`m4-backgrounds`** (`71.0%` val) i **`m4-outpaint-1.25`** (`67.0%` val).
- **Wynik (dwie bardzo wartościowe porażki eksperymentalne — [`evidence/m4_val_comparison.png`](evidence/m4_val_comparison.png), [`evidence/m4_failure_examples.png`](evidence/m4_failure_examples.png)):**
  1. **Potwierdzona pułapka jednego tła (`m4-background-one`):** Recall walidacyjny spadł do **`67.0%`** (dokładnie tyle co zwykły oversampling bez dyfuzji!), a Macro-F1 spadło z `0.8905` do `0.8788`. Sieć nauczyła się skrótu *„pomarańczowe jesienne liście = Egyptian Mau”*, który jest bezużyteczny na prawdziwych zdjęciach walidacyjnych. Zmiana na 6 różnych teł (`m4-backgrounds`) zlikwidowała skrót i podniosła recall o `+4.0 pp` (`71.0%` val, **`73.3% ± 5.3%` test**), ale Macro-F1 na teście (`0.8761`) nadal było **niższe niż dla zwykłego oversamplingu (`0.8798`)**! Na nietypowych kadrach model domalowywał **drugi cętkowany tułów kota** (`m4-backgrounds-0007`) albo rozlewał czarno-białą tonację kota na całe tło (`0018`).
  2. **Całkowita porażka outpaintingu:** Wynik walidacyjny spadał monotonicznie wraz z oddalaniem kadru: **`67.0%` (`1.25x`) → `65.0%` (`1.5x`) → `62.0%` (`2.0x`)**. Na zbiorze testowym nawet najlepszy `m4-outpaint-1.25` osiągnął tylko **`66.7% ± 4.7%`** — czyli **gorzej o `-2.0 pp` od darmowego oversamplingu (`68.7%`) i o `-4.0 pp` od klasycznej augmentacji (`70.7%`)!**
     - *Dlaczego outpainting zaszkodził?* Z dwóch powodów widocznych bezpośrednio w danych: (a) zmniejszenie zdjęcia źródłowego sprawia, że po wycięciu `224×224` drobne cętki Mau zajmują ułamek pikseli, (b) wokół studyjnych portretów z gładkim tłem model SD Inpainting traktował zmniejszony kwadrat jak wydruk i domalowywał **ozdobne ramki obrazów wiszących na ścianie lub leżących na trawie** (`m4-outpaint-1.25-0004`, `m4-outpaint-2.0-0007`), zostawiając w środku oryginalny podpis fotografa!
- **Wniosek:**
  Eksperyment z Meetingu 4 dał jednoznaczną odpowiedź przyczynową: **klasyfikator potrzebuje NOWYCH KOTÓW (nowych póz, głów, kątów oświetlenia i rozkładów cętek), a nie tylko nowych teł dla tych samych 14 osobników.**

---

## Cykl Decyzyjny 6 (Final Comparison): Weryfikacja na zbiorze testowym, bilans kosztów i rekomendacja

- **Problem:**
  Czy wybory dokonywane na 160-zdjęciowym zbiorze walidacyjnym przenoszą się bez przetasowań na nigdy wcześniej nieoglądany zbiór testowy (`240` zdjęć), jak wygląda stabilność zysku na poszczególnych seedach i czy koszt obliczeniowy ma uzasadnienie praktyczne?
- **Decyzja i uzasadnienie:**
  Zestawienie wszystkich 8 zamrożonych przebiegów testowych z Meetings 1–4, policzenie sparowanych różnic seed-po-seed względem `m1-oversample` i `m1-augment` oraz analiza czasów GPU i odrzutów safety checkera z `manifest.jsonl`.
- **Wynik ([`evidence/final_test_comparison.png`](evidence/final_test_comparison.png)):**
  - **Ranking z walidacji utrzymał się w 100% na zbiorze testowym (co do jednej pozycji!):**
    1. **`m2-scheduler-ddim` (T2I):** `77.3% ± 2.8%` Mau recall | `0.8951` Macro-F1 (**`+8.7 pp` `[+3.3, +13.3]`** vs oversample — wygrana na **5/5 seedach**; **`+6.7 pp` `[0.0, +13.3]`** vs augment)
    2. `m3-strength-0.9` (`img2img`): `76.0% ± 2.8%` | `0.8917` F1 (`+7.3 pp` vs oversample)
    3. `m3-ip-0.3` (`IP-Adapter`): `75.3% ± 3.0%` | `0.8864` F1 (`+6.7 pp` vs oversample)
    4. `m4-backgrounds` (`inpaint 6 scen`): `73.3% ± 5.3%` | `0.8761` F1 (`+4.7 pp` vs oversample, niższe F1)
    5. `m1-augment` (klasyczna augmentacja): `70.7% ± 5.5%` | `0.8789` F1
    6. `m1-oversample` (powielanie): `68.7% ± 1.8%` | `0.8798` F1
    7. `m4-outpaint-1.25` (`outpaint`): `66.7% ± 4.7%` | `0.8745` F1 (`−2.0 pp` vs oversample — regresja!)
    8. `m1-real` (niezbalansowany): `50.7% ± 8.0%` | `0.8576` F1
  - **Koszt generacji:** Tylko **`5.4–6.0 minut`** na pulę 110 obrazów na laptopowym RTX 4060 (`~3.26 GB` VRAM), przy minimalnym odsetku fałszywych blokad NSFW (`0–2%`; `1/110` w `m2-scheduler-ddim`).
- **Wniosek końcowy i rekomendacja inżynierska:**
  **UŻYĆ (USE) nieuwarunkowanej generacji Text-to-Image (`m2-scheduler-ddim`) połączonej z celowaną korektą promptu** — usunięciem słów `"bronze"` oraz `"tabby"` i dodaniem `"rosettes, marbled pattern, stripes"` do negative promptu, aby zredukować pozostałe 21 błędów na klasie Bengal dokładnie tak, jak zredukowaliśmy o połowę błędy na klasie Russian Blue (`16 → 8`).

---

## Zestawienie Zbiorcze: Co Pomogło vs. Co Nie Przyniosło Efektu

| Działanie / Eksperyment | Efekt na Recall Mau / Macro-F1 | Dlaczego zadziałało lub nie zadziałało? |
| :--- | :--- | :--- |
| **Oversampling (`m1-oversample`)** | **Pomogło silnie** (`50.7% → 68.7%` test) | Wyrównało wagę klasy mniejszościowej w funkcji straty (`15 → 70` próbek). |
| **`m1-augment` v1 (z `hue=0.05` i `fill=0`)** | **Brak efektu** nad oversample (`+2.0 pp`, w granicach szumu) | `train.py` już robił `Crop+Flip+ColorJitter`; drugi `ColorJitter(hue)` psuł barwę sierści, a obrót tworzył czarne rogi. |
| **Korekta do `m1-augment-v2` (`fill=128`, bez `hue`)** | **Pomogło umiarkowanie** (`69% → 72%` val, SD `6.5% → 2.7%`) | Wyeliminowało artefakty koloru i rogów, ale utknęło na suficie tych samych 15 kotów. |
| **4 bogate prompty (`"bronze"`, `"tabby"`) vs 1 prosty** | **Nie pomogło** (`78.0%` vs `79.0%` val) | Słowa `"bronze"` i `"tabby"` wywołały w SD 1.5 rozety Bengala (`#0001`) i pasy zebry (`#0018`). |
| **Wysokie prowadzenie `CFG=15`** | **Zaszkodziło** (`78.0% → 75.0%` val) | Przesycony kontrast CGI oddalił obrazy od naturalnych zdjęć; słowo `"Egyptian"` domalowało piramidy (`#0003`). |
| **Niskie `CFG=2`** | **Pozorny sukces / ukryta szkoda** (`82%` Mau, ale Bengal `-6 pp`) | Dryf rasy (długowłose/rude koty `#0016`) poszerzył klasę Mau kosztem precyzji na Bengalu. |
| **Zmiana samplera na `DDIM` (`CFG=7.5, 30 kroków`)** | **Najlepszy wynik** (`82.0%` val, **`77.3%` test**, F1 **`0.8951`**) | Dostarczył nowe koty i pozy bez psucia klas sąsiednich; zbił błędy Russian Blue o połowę (`16 → 8`). |
| **Silne warunkowanie zdjęciem (`img2img 0.3`, `IP 1.0`)** | **Słaby efekt** (`72%` / `71%` val vs `82%` T2I) | Kopiowało 15 kadrów, studyjne tła i podpisy fotografów (`©Chanan`), dławiąc różnorodność póz. |
| **Inpainting na 1 stałym tle (`m4-background-one`)** | **Brak efektu** (`67.0%` val, spadek F1 do `0.8788`) | Wywołało efekt *Clever Hans* — sieć skojarzyła pomarańczowe liście z rasą Mau. |
| **Inpainting na 6 tłach (`m4-backgrounds`)** | **Częściowa poprawa** (`71.0%` val / `73.3%` test, ale F1 `0.8761`) | Usunęło skrót tła, ale 14 tych samych kotów nie zastąpiło nowych osobników i póz z T2I. |
| **Outpainting `1.25x–2.0x`** | **Zaszkodziło** (`66.7%` test — **gorzej niż oversampling!**) | Zmniejszyło liczbę pikseli kota w wycinku `224×224` i domalowało ozdobne ramki wokół zdjęć studyjnych (`#0004`, `#0007`). |
