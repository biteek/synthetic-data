"""Generate visual decision-tree flowchart and 16:9 presentation slides PDF.

Aligns the presentation visuals with the instructor's decision-making framework:
Problem -> Rozwazane rozwiazania -> Decyzja i uzasadnienie -> Wynik -> Wniosek.
"""

import textwrap
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

plt.rcParams.update({"font.family": "DejaVu Sans"})

EVIDENCE_DIR = Path("evidence")
FLOWCHART_PATH = EVIDENCE_DIR / "decision_flowchart.png"
SLIDES_PDF_PATH = Path("presentation_slides.pdf")

NAVY = "#1B365D"
BLUE = "#2B6CB0"
GREEN = "#2F855A"
RED = "#C53030"
AMBER = "#B7791F"
SLATE = "#4A5568"
LIGHT_BG = "#F7FAFC"
CARD_BG = "#FFFFFF"
BORDER = "#CBD5E0"


def draw_rounded_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str = CARD_BG,
    edgecolor: str = BORDER,
    lw: float = 1.4,
    radius: float = 0.012,
):
    patch = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        transform=ax.transAxes,
        zorder=2,
    )
    ax.add_patch(patch)
    return patch


def build_decision_flowchart() -> None:
    EVIDENCE_DIR.mkdir(exist_ok=True)
    fig = plt.figure(figsize=(16, 10.5), dpi=240)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.965,
        "Schemat Decyzji Projektowych: Od Niezbalansowanych Danych do Rekomendacji T2I",
        ha="center",
        va="top",
        fontsize=16.5,
        fontweight="bold",
        color=NAVY,
    )
    ax.text(
        0.5,
        0.933,
        "Bartłomiej Cichy  |  Schemat: Problem  →  Rozważane rozwiązania  →  "
        "Decyzja i uzasadnienie  →  Wynik  →  Wniosek na kolejny etap",
        ha="center",
        va="top",
        fontsize=10.5,
        color=SLATE,
    )

    cols = [
        ("1. PROBLEM", 0.025, 0.175, "#FFF5F5", RED),
        ("2. ROZWAŻANE OPCJE", 0.215, 0.180, "#FFFAF0", AMBER),
        ("3. DECYZJA I POWÓD", 0.410, 0.195, "#EBF8FF", BLUE),
        ("4. WYNIK (VAL / TEST)", 0.620, 0.170, "#F0FFF4", GREEN),
        ("5. WNIOSEK DALEJ", 0.805, 0.170, "#F7FAFC", NAVY),
    ]

    for title, cx, cw, _bg, col in cols:
        draw_rounded_box(
            ax, cx, 0.880, cw, 0.036, facecolor=col, edgecolor=col, lw=1.0
        )
        ax.text(
            cx + cw / 2,
            0.898,
            title,
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="white",
            zorder=3,
        )

    cycles = [
        (
            "M1: Klasyczny sufit",
            "15 zdjęć Mau vs 70/rasę\n(val 48%, test 50.7%).\n"
            "m1-augment v1 dało tylko\n+2 pp nad oversample.",
            "• Zostawić v1 (69% val)\n• Zbadać train.py i usunąć\n"
            "  podwójny ColorJitter\n  oraz czarne rogi (fill=0)",
            "m1-augment-v2 (val-only):\nRandomAffine(fill=128) +\n"
            "kontrast/ostrość/blur,\nbez ruszania odcienia hue.",
            "Val Mau: 69% → 72.0%\nSD spadło: 6.5% → 2.7%\n"
            "(Test v1: 70.7% vs\noversample 68.7%)",
            "Poprawa stabilizuje\ntrening, ale ~72% to sufit\n"
            "15 tych samych kotów.\n→ Potrzebna synteza T2I.",
        ),
        (
            "M2a: Pułapka promptu",
            "Jak opisać Mau w SD 1.5,\nby uzyskać różnorodność\n"
            "scenerii i umaszczenia?",
            "• 1 prosty prompt (basic)\n• 4 bogate prompty:\n"
            "  silver, bronze spotted,\n  silver tabby, windowsill",
            "4 prompty jako baza\nm2-base do kontrolowanych\n"
            "sweepów (zmiana 1 osi\nnaraz od stałej bazy).",
            "Prosty: 79.0% val\n4 prompty: 78.0% val\n"
            "'bronze' → rozety Bengala\n'tabby' → pasy zebry!",
            "Bogatszy prompt ≠ lepszy:\nsłowa 'bronze'/'tabby'\n"
            "aktywują silniejsze rasy.\n→ Badamy CFG i sampler.",
        ),
        (
            "M2b: CFG vs Sampler",
            "Który parametr SD 1.5\npomaga CNN? Remis 82%\nval: CFG=2 vs DDIM.",
            "• Sweepy: steps (5,10,30),\n  CFG (2,7.5,15), sampler\n"
            "• Wybór lidera na test:\n  CFG=2 vs DDIM (oba 82%)",
            "Sprawdzam skutki uboczne!\nCFG=2 psuje Bengala (77%).\n"
            "Wybieram m2-scheduler-ddim\n(Bengal 82%, F1 0.9083).",
            "CFG 15 najgorsze (75%,\npiramidy!). Steps=5: 79%.\n"
            "Test DDIM: 77.3% ± 2.8%\n(+8.7 pp nad oversample).",
            "Estetyka dla oka ≠ zysk\nCNN. DDIM zbija błędy\n"
            "R.Blue (16→8), zostaje\nBengal (21) → testujemy M3.",
        ),
        (
            "M3: Bliskość do zdjęć",
            "Czy warunkowanie 15\nzdjęciami treningowymi\nnaprawi cętki (Bengala)?",
            "• img2img: strength\n  0.3, 0.5, 0.7, 0.9\n"
            "• IP-Adapter: scale\n  0.3, 0.5, 0.7, 1.0 (ddim)",
            "Pełny sweep bliskości;\nna test wybieram skrajnie\n"
            "słabe kotwiczenie:\nstrength=0.9 i ip=0.3.",
            "img2img rośnie: 72→78%\nIP-Adapter spada: 74→71%\n"
            "Bliskie kopie powielają\npodpisy ©Chanan! Test: 76%.",
            "Im dalej od 15 zdjęć, tym\nlepiej! Kotwiczenie dusi\n"
            "nowe pozy i kadry.\n→ Czy chodzi tylko o tło?",
        ),
        (
            "M4: Koty czy tła?",
            "Czy CNN potrzebuje\nnowych kotów, czy tylko\nnowych teł dla 14 Mau?",
            "• Inpaint: 1 stałe tło vs\n  6 różnych teł (14 źródeł)\n"
            "• Outpaint: oddalenie\n  1.25x, 1.5x, 2.0x",
            "Testuję hipotezę skrótu\ntła (1 vs 6 scen) oraz\n"
            "skalę kota w kadrze 224px.\nTest: 6-scen i 1.25x.",
            "1 tło = skrót (67% val).\n6 teł: 71% val / 73.3% test\n"
            "(ale F1 0.876). Outpaint:\nporażka 66.7% + ramki!",
            "Same tła nie wystarczą,\na outpaint szkodzi (<M1).\n"
            "CNN potrzebuje NOWYCH\nkotów i póz (jak w M2).",
        ),
        (
            "Finał: Rekomendacja",
            "Czy ranking walidacyjny\nutrzyma się na 240\nzdjęciach testowych?",
            "• Porównanie 8 zamrożonych\n  zwycięzców na teście\n"
            "  (5 seedów + koszt GPU\n  i odrzuty NSFW)",
            "Rekomendacja: USE dla\nczystego T2I (ddim) +\n"
            "korekta promptu ('bronze'\ni 'tabby' do usunięcia).",
            "100% zgodności rankingu!\n#1 DDIM: 77.3% (F1 0.895)\n"
            "5/5 seedów > oversample.\nKoszt: ~6 min, 1/110 NSFW.",
            "Syntetyczne T2I przełamuje\nsufit 15 zdjęć bez szkody\n"
            "dla 7 pozostałych ras\n(precyzja i F1 rosną).",
        ),
    ]

    row_top = 0.862
    row_gap = 0.138
    box_h = 0.118

    for idx, (stage_lbl, c1, c2, c3, c4, c5) in enumerate(cycles):
        ry = row_top - idx * row_gap - box_h
        texts = [c1, c2, c3, c4, c5]

        for col_i, ((_, cx, cw, bg, col), txt) in enumerate(
            zip(cols, texts, strict=True)
        ):
            draw_rounded_box(ax, cx, ry, cw, box_h, facecolor=bg, edgecolor=col, lw=1.2)
            if col_i == 0:
                ax.text(
                    cx + 0.008,
                    ry + box_h - 0.010,
                    stage_lbl,
                    ha="left",
                    va="top",
                    fontsize=8.3,
                    fontweight="bold",
                    color=col,
                    zorder=4,
                )
                ax.text(
                    cx + 0.008,
                    ry + box_h - 0.030,
                    txt,
                    ha="left",
                    va="top",
                    fontsize=7.7,
                    color="#1A202C",
                    linespacing=1.25,
                    zorder=4,
                )
            else:
                ax.text(
                    cx + 0.008,
                    ry + box_h - 0.012,
                    txt,
                    ha="left",
                    va="top",
                    fontsize=7.8,
                    color="#1A202C",
                    linespacing=1.28,
                    zorder=4,
                )

            if col_i < 4:
                next_cx = cols[col_i + 1][1]
                ax.annotate(
                    "",
                    xy=(next_cx - 0.002, ry + box_h / 2),
                    xytext=(cx + cw + 0.002, ry + box_h / 2),
                    arrowprops=dict(arrowstyle="->", color=SLATE, lw=1.4),
                    zorder=5,
                )

        if idx < len(cycles) - 1:
            next_ry_top = row_top - (idx + 1) * row_gap
            mid_y = ry - 0.010
            ax.plot(
                [0.89, 0.89, 0.11, 0.11],
                [ry, mid_y, mid_y, next_ry_top + 0.003],
                color="#718096",
                lw=1.1,
                linestyle="--",
                zorder=1,
            )
            ax.annotate(
                "",
                xy=(0.11, next_ry_top),
                xytext=(0.11, next_ry_top + 0.006),
                arrowprops=dict(arrowstyle="->", color="#718096", lw=1.3),
                zorder=5,
            )

    fig.savefig(FLOWCHART_PATH, dpi=240)
    plt.close(fig)
    print(f"Saved {FLOWCHART_PATH}")


def new_slide(title: str, subtitle: str, slide_num: int, total_slides: int):
    fig = plt.figure(figsize=(13.33, 7.5), dpi=180)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    banner = mpatches.Rectangle((0, 0.885), 1, 0.115, facecolor=NAVY, zorder=1)
    ax.add_patch(banner)
    ax.text(
        0.04,
        0.955,
        title,
        fontsize=17,
        fontweight="bold",
        color="white",
        va="center",
        zorder=2,
    )
    ax.text(
        0.04,
        0.910,
        subtitle,
        fontsize=10.5,
        color="#CBD5E0",
        va="center",
        zorder=2,
    )

    ax.plot([0.04, 0.96], [0.052, 0.052], color="#E2E8F0", lw=0.9)
    ax.text(
        0.04,
        0.026,
        "Bartłomiej Cichy  |  Synthetic Data Generation with Diffusion Models  "
        "|  Schemat podejmowania decyzji",
        fontsize=8.5,
        color=SLATE,
        va="center",
    )
    ax.text(
        0.96,
        0.026,
        f"Slajd {slide_num} / {total_slides}",
        fontsize=8.5,
        color=SLATE,
        va="center",
        ha="right",
    )
    return fig, ax


def add_decision_cards(ax, items: list[tuple[str, str, str]], x=0.04, w=0.44):
    """Draw vertical stack of Problem -> Rozwiazania -> Decyzja -> Wynik -> Wniosek."""
    y_cursor = 0.845
    colors = {
        "PROBLEM": ("#FFF5F5", RED),
        "ROZWAŻANE ROZWIĄZANIA": ("#FFFAF0", AMBER),
        "DECYZJA I UZASADNIENIE": ("#EBF8FF", BLUE),
        "WYNIK": ("#F0FFF4", GREEN),
        "WNIOSEK": ("#F7FAFC", NAVY),
    }
    for label, text, height_hint in items:
        h = float(height_hint)
        bg, col = colors[label]
        draw_rounded_box(
            ax, x, y_cursor - h, w, h, facecolor=bg, edgecolor=col, lw=1.3
        )
        ax.text(
            x + 0.014,
            y_cursor - 0.014,
            label,
            fontsize=8.8,
            fontweight="bold",
            color=col,
            va="top",
            zorder=3,
        )
        wrapped_lines = []
        for line in text.split("\n"):
            wrapped_lines.extend(textwrap.wrap(line, width=56) or [""])
        ax.text(
            x + 0.014,
            y_cursor - 0.038,
            "\n".join(wrapped_lines),
            fontsize=8.4,
            color="#1A202C",
            va="top",
            linespacing=1.26,
            zorder=3,
        )
        y_cursor -= h + 0.016


def place_img(fig, rect: list[float], img_path: str, caption: str = ""):
    ax_img = fig.add_axes(rect)
    ax_img.imshow(mpimg.imread(img_path))
    ax_img.axis("off")
    if caption:
        wrapped_cap = textwrap.fill(caption, width=74)
        fig.text(
            rect[0] + rect[2] / 2,
            rect[1] - 0.008,
            wrapped_cap,
            ha="center",
            va="top",
            fontsize=8.2,
            style="italic",
            color="#2D3748",
            linespacing=1.22,
        )


def build_slides_pdf() -> None:
    total = 8
    with PdfPages(SLIDES_PDF_PATH) as pdf:
        # SLIDE 1: Overview & Full Decision Flowchart
        fig, _ax = new_slide(
            "Schemat Decyzji w Projekcie: Syntetyczne Dane dla Egyptian Mau",
            "Bartłomiej Cichy  |  Oxford-IIIT Pet (8 ras, budżet +55 zdjęć, "
            "EfficientNet-B0, 5 seedów)",
            1,
            total,
        )
        place_img(fig, [0.025, 0.065, 0.95, 0.805], str(FLOWCHART_PATH))
        pdf.savefig(fig)
        plt.close(fig)

        # SLIDE 2: Cycle 1 - Meeting 1
        fig, ax = new_slide(
            "Cykl 1 (Meeting 1): Dlaczego pierwsza augmentacja nie zadziałała?",
            "Diagnoza podwójnego ColorJittera w train.py i sufit 15 prawdziwych kotów",
            2,
            total,
        )
        add_decision_cards(
            ax,
            [
                (
                    "PROBLEM",
                    "15 zdjęć Egyptian Mau vs 70 dla pozostałych 7 ras daje tylko "
                    "48.0% val / 50.7% test recall (74/150 błędów: 45 Bengal, "
                    "25 Russian Blue). Moje pierwsze m1-augment (v1) dało zaledwie "
                    "+2.0 pp ponad zwykłe powielanie zdjęć (69.0% vs 67.0% val).",
                    "0.165",
                ),
                (
                    "ROZWAŻANE ROZWIĄZANIA",
                    "A) Uznać, że augmentacja klasyczna nie działa i iść dalej.\n"
                    "B) Przeanalizować kod train.py, zidentyfikować konflikt "
                    "transformacji i przebudować augment() (m1-augment-v2).",
                    "0.125",
                ),
                (
                    "DECYZJA I UZASADNIENIE",
                    "W train.py odkryłem, że TRAIN_TRANSFORM już nakłada Crop, Flip "
                    "i ColorJitter(0.15) na każdą metodę! Moje v1 dokładało drugi "
                    "ColorJitter(hue=0.05) (psując kolor sierści) i czarne rogi "
                    "(fill=0). W v2 dałem RandomAffine(fill=128) + kontrast/blur "
                    "i zostawiłem v2 tylko na walidacji (higiena zbioru testowego).",
                    "0.185",
                ),
                (
                    "WYNIK",
                    "Val Mau recall wzrósł: 67.0% (oversample) → 69.0% (v1) → "
                    "72.0% ± 2.7% (v2 — rozrzut SD spadł o ponad połowę z 6.5%!), "
                    "val Macro-F1: 0.8953.",
                    "0.125",
                ),
                (
                    "WNIOSEK",
                    "Usunięcie błędu hue/czarnych rogów pomogło, ale ~72% to twardy "
                    "sufit: przekształcenia afiniczne wciąż obracają te same 15 "
                    "kotów. Brakuje nowych osobników i póz → przechodzimy do SD 1.5.",
                    "0.125",
                ),
            ],
        )
        place_img(
            fig,
            [0.50, 0.46, 0.47, 0.39],
            "evidence/m1_mau_recall.png",
            "Recall Egyptian Mau dla baz klasycznych (5 seedów).",
        )
        place_img(
            fig,
            [0.50, 0.08, 0.47, 0.34],
            "evidence/m1_mau_misclassifications.png",
            "Główne kierunki pomyłek: Bengal (cętki) i Russian Blue (srebro).",
        )
        pdf.savefig(fig)
        plt.close(fig)

        # SLIDE 3: Cycle 2 - Meeting 2 Prompts & Visual Failures
        fig, ax = new_slide(
            "Cykl 2 (Meeting 2A): Nieudana próba ze „zróżnicowanymi” promptami",
            "Jak pozornie trafne słowa ('bronze spotted', 'silver tabby') "
            "wprowadziły cechy Bengala i zebry",
            3,
            total,
        )
        add_decision_cards(
            ax,
            [
                (
                    "PROBLEM",
                    "Jak sformułować prompty T2I w SD 1.5, aby uzyskać różnorodne "
                    "scenerie i odmiany kolorystyczne bez przeuczenia do 1 kadru?",
                    "0.120",
                ),
                (
                    "ROZWAŻANE ROZWIĄZANIA",
                    "A) 1 prosty prompt: 'a photo of an Egyptian Mau cat' "
                    "(pool-mau-basic).\n"
                    "B) 4 bogate prompty opisujące odmiany i tła: silver/floor, "
                    "bronze spotted/garden, silver tabby/sofa, grey/windowsill.",
                    "0.145",
                ),
                (
                    "DECYZJA I UZASADNIENIE",
                    "Przyjąłem 4 zróżnicowane prompty jako bazę m2-base, licząc na "
                    "bogatszy rozkład oświetlenia i teł, a następnie porównałem je "
                    "na walidacji z 1 prostym promptem przy identycznych ustawieniach.",
                    "0.150",
                ),
                (
                    "WYNIK",
                    "Zaskoczenie: 4 bogate prompty (78.0% val, F1 0.9032) wypadły "
                    "minimalnie gorzej niż 1 prosty prompt (79.0% val, F1 0.9060)! "
                    "Arkusze stykowe ujawniły wyciek rozet Bengala (#0001) z frazy "
                    "'bronze spotted' oraz pasów zebry (#0018) ze słowa 'tabby'.",
                    "0.175",
                ),
                (
                    "WNIOSEK",
                    "Słowa 'bronze' i 'tabby' mają w SD 1.5 silniejszy priorytet dla "
                    "Bengala i pręgowanych kotów niż dla rzadkiego Mau. Zachowałem "
                    "bazę m2-base dla czystości sweepów, notując źródło błędów.",
                    "0.135",
                ),
            ],
        )
        place_img(
            fig,
            [0.495, 0.13, 0.48, 0.70],
            "evidence/m2_failure_examples.png",
            "Zidentyfikowane awarie na contact sheetach Meetingu 2 "
            "(rozety Bengala, pasy zebry, bezgłowe koty przy 5 krokach, "
            "piramida przy CFG=15, blokada NSFW).",
        )
        pdf.savefig(fig)
        plt.close(fig)

        # SLIDE 4: Cycle 3 - Meeting 2 Sweeps & Tie-Breaker Decision
        fig, ax = new_slide(
            "Cykl 3 (Meeting 2B): Paradoks CFG oraz rozstrzygnięcie remisu 82%",
            "Dlaczego ładniejszy obraz (CFG=15) szkodzi, a wybór między CFG=2 "
            "i DDIM wymaga analizy innych ras",
            4,
            total,
        )
        add_decision_cards(
            ax,
            [
                (
                    "PROBLEM",
                    "Która oś generacji (steps, guidance, scheduler) realnie poprawia "
                    "klasyfikator? Oraz kogo wybrać na zbiór testowy, gdy "
                    "m2-guidance-2 i m2-scheduler-ddim remisują na 82.0% Mau recall?",
                    "0.145",
                ),
                (
                    "ROZWAŻANE ROZWIĄZANIA",
                    "Sweepy 1-parametrowe od m2-base: steps ∈ {5, 10, 30}, "
                    "CFG ∈ {2, 7.5, 15}, scheduler ∈ {dpm, euler, ddim}. "
                    "Następnie analiza kompromisu Mau vs pozostałe 7 ras.",
                    "0.130",
                ),
                (
                    "DECYZJA I UZASADNIENIE",
                    "Odrzuciłem wysokie CFG=15 (hiper-kontrast CGI + piramidy za "
                    "oknem → spadek do 75%). Przy remisie 82.0% odrzuciłem CFG=2, bo "
                    "rozmycie cech rasy obniżyło val recall Bengala z 83% do 77%! "
                    "Wybrałem m2-scheduler-ddim (najwyższe Macro-F1: 0.9083, Bengal "
                    "82%) i przeniosłem scheduler DDIM do Meetingów 3 i 4.",
                    "0.195",
                ),
                (
                    "WYNIK",
                    "Test m2-scheduler-ddim: 77.3% ± 2.8% Mau recall (+8.7 pp nad "
                    "oversample, +6.7 pp nad augment), Macro-F1 0.8951. Pomyłki "
                    "z Russian Blue spadły o połowę (16 → 8), Bengal bez zmian (21).",
                    "0.140",
                ),
                (
                    "WNIOSEK",
                    "Estetyka dla człowieka ≠ użyteczność dla CNN (nawet 5 kroków "
                    "dało 79%!). Wybór wyłącznie po recallu klasy mniejszościowej "
                    "byłby błędem — Macro-F1 uchroniło przed degradacją Bengala.",
                    "0.115",
                ),
            ],
        )
        place_img(
            fig,
            [0.495, 0.45, 0.48, 0.40],
            "evidence/m2_sweeps.png",
            "Sweepy Meetingu 2 — panel B pokazuje pułapkę CFG=2 na Bengalu.",
        )
        place_img(
            fig,
            [0.495, 0.085, 0.48, 0.325],
            "evidence/m2_test_vs_baselines.png",
            "Wynik testowy m2-scheduler-ddim na tle wszystkich baz z Meetingu 1.",
        )
        pdf.savefig(fig)
        plt.close(fig)

        # SLIDE 5: Cycle 4 - Meeting 3 Photo Conditioning
        fig, ax = new_slide(
            "Cykl 4 (Meeting 3): Czy warunkowanie prawdziwymi zdjęciami pomaga?",
            "Hipoteza naprawy cętek przez img2img i IP-Adapter — dlaczego "
            "zbyt bliskie kopie przegrywają z T2I",
            5,
            total,
        )
        add_decision_cards(
            ax,
            [
                (
                    "PROBLEM",
                    "Skoro prompt tekstowy w M2 zostawił 21 pomyłek z Bengalem, "
                    "czy generacja startująca z 15 prawdziwych zdjęć treningowych "
                    "Mau lepiej zachowa autentyczne cętki? Jak blisko nich zostać?",
                    "0.145",
                ),
                (
                    "ROZWAŻANE ROZWIĄZANIA",
                    "A) img2img (przestrzeń latent/pikseli): strength 0.3, 0.5, 0.7, "
                    "0.9.\n"
                    "B) IP-Adapter (embedding obrazu CLIP): scale 0.3, 0.5, 0.7, 1.0.\n"
                    "(Wszystkie pule z wybranym wcześniej schedulerem DDIM).",
                    "0.140",
                ),
                (
                    "DECYZJA I UZASADNIENIE",
                    "Po inspekcji contact sheetów i krzywych walidacji wybrałem na "
                    "test warianty NAJDALSZE od oryginałów w obu trybach: "
                    "m3-strength-0.9 (78.0% val) oraz m3-ip-0.3 (74.0% val).",
                    "0.135",
                ),
                (
                    "WYNIK",
                    "Obie krzywe udowodniły to samo z dwóch stron: img2img rośnie "
                    "gdy ucieka od zdjęcia (72% → 76% → 77% → 78%), a IP-Adapter "
                    "spada gdy rośnie siła zdjęcia (74% → 73% → 71% → 71%). Niskie "
                    "strength kopiowało nawet podpisy fotografów (©Chanan)! Na teście: "
                    "76.0% (img2img) i 75.3% (IP) — mniej niż czyste T2I (77.3%).",
                    "0.185",
                ),
                (
                    "WNIOSEK",
                    "Warunkowanie zdjęciem lekko zmniejszyło błędy Bengala (21→19), "
                    "ale uwięziło model w 15 studyjnych kadrach i pozach. Różnorodność "
                    "pozy waży dla CNN więcej niż wierność pojedynczym zdjęciom.",
                    "0.120",
                ),
            ],
        )
        place_img(
            fig,
            [0.495, 0.44, 0.48, 0.41],
            "evidence/m3_proximity_grid.png",
            "Od niemal-kopii (z podpisem ©Chanan przy 0.3) do nowych scen.",
        )
        place_img(
            fig,
            [0.495, 0.085, 0.48, 0.315],
            "evidence/m3_sweeps.png",
            "Przeciwne kierunki osi = ten sam wniosek: im dalej od 15 zdjęć, "
            "tym lepiej.",
        )
        pdf.savefig(fig)
        plt.close(fig)

        # SLIDE 6: Cycle 5 - Meeting 4 Editing Photos
        fig, ax = new_slide(
            "Cykl 5 (Meeting 4): Nowe koty czy nowe tła? Dwie pouczające porażki",
            "Eksperymentalny dowód na skrót tła (1 vs 6 scen) oraz artefakty "
            "ramek obrazów w outpaintingu",
            6,
            total,
        )
        add_decision_cards(
            ax,
            [
                (
                    "PROBLEM",
                    "Czy klasyfikatorowi wystarczą te same prawdziwe koty (100% "
                    "oryginalnych pikseli kota), jeśli tylko wymienimy im studyjne "
                    "tła (inpaint) lub oddalimy kadr (outpaint)?",
                    "0.135",
                ),
                (
                    "ROZWAŻANE ROZWIĄZANIA",
                    "• Inpaint (14 źródeł; Egyptian_Mau_165 bez maski kota): test "
                    "kontrolny 1 stałego tła (jesienna ławka) vs 6 różnych scen.\n"
                    "• Outpaint (15 źródeł, 6 scen): skale 1.25x, 1.5x, 2.0x.",
                    "0.135",
                ),
                (
                    "DECYZJA I UZASADNIENIE",
                    "Celowo zestawiłem 1 tło z 6 tłami, by zmierzyć efekt uczenia na "
                    "skróty (shortcut learning). Na test wziąłem m4-backgrounds "
                    "(71% val) i najmniejszy outpaint m4-outpaint-1.25 (67% val).",
                    "0.140",
                ),
                (
                    "WYNIK",
                    "1) 1 tło = pułapka skrótu (67.0% val, spadek F1 do 0.8788). "
                    "6 teł podniosło recall do 71% val / 73.3% test (F1 0.8761).\n"
                    "2) Outpaint poniósł klęskę: 67% → 65% → 62% val, a na teście "
                    "66.7% (gorzej od zwykłego oversamplingu 68.7%!), malując "
                    "ozdobne ramki obrazów wokół studyjnych portretów (#0004, #0007).",
                    "0.190",
                ),
                (
                    "WNIOSEK",
                    "Podmiana tła nie zastąpi nowych kotów (73.3% vs 77.3% T2I i "
                    "niższe F1), a pomniejszanie kota w outpaintingu niszczy detale "
                    "cętek w kadrze 224×224 i dokłada artefakty obramowań.",
                    "0.125",
                ),
            ],
        )
        place_img(
            fig,
            [0.495, 0.485, 0.48, 0.355],
            "evidence/m4_val_comparison.png",
            "Walidacja M4: skrót 1 tła vs 6 teł (A) oraz spadek outpaintingu (B).",
        )
        place_img(
            fig,
            [0.495, 0.085, 0.48, 0.355],
            "evidence/m4_failure_examples.png",
            "Awarie M4: drugi tułów kota (#0007), czarno-białe tło (#0018), "
            "ramki obrazów (#0004, #0007).",
        )
        pdf.savefig(fig)
        plt.close(fig)

        # SLIDE 7: What Helped vs What Failed Summary Matrix
        fig, ax = new_slide(
            "Podsumowanie Doświadczeń: Co Pomogło, a Co Nie Zadziałało (i Dlaczego)",
            "Synteza wniosków przyczynowo-skutkowych ze wszystkich 25 przebiegów "
            "treningowych (125 modeli)",
            7,
            total,
        )

        draw_rounded_box(
            ax, 0.04, 0.085, 0.445, 0.76, facecolor="#F0FFF4", edgecolor=GREEN, lw=1.6
        )
        ax.text(
            0.06,
            0.82,
            "CO POMOGŁO (I DLACZEGO)",
            fontsize=11.5,
            fontweight="bold",
            color=GREEN,
            va="top",
        )
        helped_text = (
            "1. Równomierny oversampling (+18.0 pp na teście: 50.7% → 68.7%)\n"
            "   Wyrównał wagę klasy mniejszościowej w funkcji straty (z 15 do 70).\n\n"
            "2. Usunięcie podwójnego ColorJittera w m1-augment-v2 (69% → 72% val)\n"
            "   Eliminacja przesunięć hue=0.05 i czarnych rogów (fill=128) obcięła\n"
            "   wariancję między seedami o ponad połowę (SD: 6.5% → 2.7%).\n\n"
            "3. Czysta generacja T2I z DDIM (+8.7 pp nad oversample: 77.3% test)\n"
            "   Dostarczyła zupełnie nowych kotów, kątów głowy i póz; wygrała na\n"
            "   wszystkich 5 seedach, zbijając pomyłki z Russian Blue o 50% (16→8).\n\n"
            "4. Wybór puli po Macro-F1 i klasach sąsiednich (a nie samym Mau)\n"
            "   Pozwolił odrzucić pozorne zwycięstwo CFG=2 (które psuło Bengala)\n"
            "   i utrzymać 100% zgodności rankingu między walidacją a testem.\n\n"
            "5. Rozbicie inpaintingu na 6 różnych scen (+4.0 pp względem 1 tła)\n"
            "   Zlikwidowało wyuczony skrót pojedynczego tła (jesiennych liści)."
        )
        ax.text(
            0.06,
            0.77,
            helped_text,
            fontsize=8.6,
            color="#1A202C",
            va="top",
            linespacing=1.32,
        )

        draw_rounded_box(
            ax, 0.515, 0.085, 0.445, 0.76, facecolor="#FFF5F5", edgecolor=RED, lw=1.6
        )
        ax.text(
            0.535,
            0.82,
            "CO NIE ZADZIAŁAŁO / ZASKOCZYŁO (I WNIOSEK)",
            fontsize=11.5,
            fontweight="bold",
            color=RED,
            va="top",
        )
        failed_text = (
            "1. Wysokie CFG=15 (-3.0 pp względem bazy, najgorsze T2I: 75.0% val)\n"
            "   Ostre dla ludzkiego oka obrazy miały sztuczny kontrast CGI i piramidy\n"
            "   za oknem — oddaliły rozkład cech od naturalnych zdjęć Oxford-Pet.\n\n"
            "2. Rozbudowane prompty z 'bronze spotted' i 'silver tabby' (78% vs 79%)\n"
            "   Aktywowały w SD 1.5 rozety Bengala i pasy zebry, przez co błędy\n"
            "   Mau→Bengal na teście utrzymały się na poziomie 21/150.\n\n"
            "3. Bliskie warunkowanie zdjęciem (img2img 0.3: 72%, IP-Adapter 1.0: 71%)\n"
            "   Kopiowało tych samych 15 studyjnych póz, tła i znaki wodne (©Chanan)."
            "\n\n"
            "4. Inpainting na 1 stałym tle (67.0% val — zero zysku nad oversample)\n"
            "   Klasyczny efekt Clever Hans: sieć uczyła się liści zamiast kota.\n\n"
            "5. Outpainting 1.25x–2.0x (66.7% test — GORZEJ niż bez dyfuzji!)\n"
            "   Zmniejszył udział pikseli kota w wycinku 224×224 i domalował\n"
            "   ozdobne ramki wokół studyjnych portretów."
        )
        ax.text(
            0.535,
            0.77,
            failed_text,
            fontsize=8.6,
            color="#1A202C",
            va="top",
            linespacing=1.32,
        )

        pdf.savefig(fig)
        plt.close(fig)

        # SLIDE 8: Cycle 6 - Final Test Verification & Engineering Recommendation
        fig, ax = new_slide(
            "Cykl 6 (Finał): Weryfikacja na Zbiorze Testowym i Rekomendacja",
            "100% zgodności rankingu walidacja → test  |  Analiza kosztów i "
            "kolejny krok produkcyjny",
            8,
            total,
        )
        place_img(
            fig,
            [0.035, 0.36, 0.93, 0.50],
            "evidence/final_test_comparison.png",
        )
        draw_rounded_box(
            ax, 0.04, 0.075, 0.92, 0.255, facecolor=LIGHT_BG, edgecolor=NAVY, lw=1.5
        )
        rec_paragraphs = [
            "REKOMENDACJA KOŃCOWA: UŻYĆ DANYCH SYNTETYCZNYCH T2I "
            "(m2-scheduler-ddim) Z KOREKTĄ PROMPTU",
            "• Dowód skuteczności: Ranking z walidacji pokrył się w 100% z testem "
            "(77.3% > 76.0% > 75.3% > 73.3% > 70.7% > 68.7% > 66.7% > 50.7%). "
            "m2-scheduler-ddim wygrywa z oversamplingiem na wszystkich 5 seedach "
            "(+3.3 do +13.3 pp, średnio +8.7 pp), obniża wariancję SD o połowę "
            "(2.8% vs 5.5%) i podnosi Macro-F1 wszystkich 8 ras do 0.8951.",
            "• Niski koszt praktyczny: ~6.0 minut na 110 obrazów na laptopowym "
            "RTX 4060 (~3.26 GB VRAM), tylko 1/110 (0.9%) odrzucony przez filtr "
            "NSFW (automatycznie pomijany przez manifest).",
            "• Konkretny następny krok wynikający z analizy błędów: Usunąć z "
            "promptów słowa 'bronze' oraz 'tabby' i dodać 'rosettes, stripes' do "
            "negative promptu, aby zredukować pozostałe 21 błędów na klasie Bengal.",
        ]
        wrapped_rec = []
        for idx_p, para in enumerate(rec_paragraphs):
            if idx_p == 0:
                wrapped_rec.append(para)
            else:
                wrapped_rec.extend(
                    textwrap.wrap(para, width=116, subsequent_indent="  ")
                )
        ax.text(
            0.058,
            0.312,
            "\n".join(wrapped_rec),
            fontsize=8.6,
            color="#1A202C",
            va="top",
            linespacing=1.28,
        )
        pdf.savefig(fig)
        plt.close(fig)

    print(f"Saved {SLIDES_PDF_PATH}")


if __name__ == "__main__":
    build_decision_flowchart()
    build_slides_pdf()
