"""Generate decision-tree diagram and 16:9 presentation slides PDF.

Summarizes the experimental methods, decisions, results, and visual evidence
across Meetings 1-4 in an easy-to-read 16:9 slide layout.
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

NAVY = "#162D4C"
BLUE = "#2B6CB0"
GREEN = "#276749"
RED = "#C53030"
AMBER = "#B7791F"
PURPLE = "#553C9A"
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
    radius: float = 0.010,
):
    patch = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.003,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        transform=ax.transAxes,
        zorder=2,
    )
    ax.add_patch(patch)
    return patch


def draw_slide_table(
    fig,
    rect: list[float],
    col_labels: list[str],
    rows: list[list[str]],
    col_widths: list[float] | None = None,
    highlight_rows: set[int] | None = None,
    font_size: float = 8.4,
    row_scale: float = 1.38,
):
    ax_tbl = fig.add_axes(rect)
    ax_tbl.axis("off")
    tbl = ax_tbl.table(
        cellText=rows,
        colLabels=col_labels,
        colWidths=col_widths,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(font_size)
    tbl.scale(1.0, row_scale)
    highlight_rows = highlight_rows or set()
    for (r, _c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CBD5E0")
        cell.set_linewidth(0.7)
        if r == 0:
            cell.set_facecolor(NAVY)
            cell.set_text_props(color="white", fontweight="bold")
        elif (r - 1) in highlight_rows:
            cell.set_facecolor("#E6FFFA")
            cell.set_text_props(fontweight="bold", color="#1A202C")
        elif r % 2 == 0:
            cell.set_facecolor("#F8FAFC")
        else:
            cell.set_facecolor("#FFFFFF")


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
        "Schemat Decyzji i Metod Projektowych (Meetings 1–4 → Porównanie Końcowe)",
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
        "Decyzja i uzasadnienie  →  Wynik  →  Wniosek",
        ha="center",
        va="top",
        fontsize=10.5,
        color=SLATE,
    )

    cols = [
        ("1. METODA I PROBLEM", 0.025, 0.180, "#FFF5F5", RED),
        ("2. ROZWAŻANE OPCJE", 0.220, 0.178, "#FFFAF0", AMBER),
        ("3. DECYZJA I POWÓD", 0.413, 0.192, "#EBF8FF", BLUE),
        ("4. WYNIK (VAL / TEST)", 0.620, 0.170, "#F0FFF4", GREEN),
        ("5. WNIOSEK DALEJ", 0.805, 0.170, "#F7FAFC", NAVY),
    ]

    for title, cx, cw, _bg, col in cols:
        draw_rounded_box(ax, cx, 0.880, cw, 0.036, facecolor=col, edgecolor=col, lw=1.0)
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
            "M1: Oversample & Augment",
            "15 zdjęć Mau vs 70/rasę\n(val 48%, test 50.7%).\n"
            "m1-augment v1 dało tylko\n+2 pp nad oversample.",
            "• Zostawić v1 (69% val)\n• Zbadać train.py i usunąć\n"
            "  podwójny ColorJitter\n  oraz czarne rogi (fill=0)",
            "m1-augment-v2 (val-only):\nRandomAffine(fill=128) +\n"
            "kontrast/ostrość/blur,\nbez ruszania odcienia hue.",
            "Val Mau: 69% → 72.0%\nSD spadło: 6.5% → 2.7%\n"
            "(Test v1: 70.7% vs\noversample 68.7%)",
            "Poprawa stabilizuje\ntrening, ale ~72% to sufit\n"
            "15 tych samych kotów.\n→ Przejście do T2I (SD 1.5).",
        ),
        (
            "M2: Text-to-Image (Prompty)",
            "Jak opisać Mau w SD 1.5,\nby uzyskać różnorodność\n"
            "scenerii i umaszczenia?",
            "• 1 prosty prompt (basic)\n• 4 bogate prompty:\n"
            "  silver, bronze spotted,\n  silver tabby, windowsill",
            "4 prompty jako stała baza\nm2-base do kontrolowanych\n"
            "sweepów (zmiana 1 osi\nnaraz od stałej bazy).",
            "1 prosty: 79.0% val\n4 prompty: 78.0% val\n"
            "'bronze' → rozety Bengala\n'tabby' → pasy zebry.",
            "Bogatszy prompt ≠ lepszy:\nsłowa 'bronze'/'tabby'\n"
            "aktywują silniejsze rasy.\n→ Sweep CFG, steps, sampler.",
        ),
        (
            "M2: Text-to-Image (Sampler)",
            "Który parametr SD 1.5\npomaga CNN? Remis 82%\nval: CFG=2 vs DDIM.",
            "• Sweepy: steps (5,10,30),\n  CFG (2,7.5,15), sampler\n"
            "• Wybór lidera na test:\n  CFG=2 vs DDIM (oba 82%)",
            "Sprawdzono skutki uboczne:\nCFG=2 psuje Bengala (77%).\n"
            "Wybrano m2-scheduler-ddim\n(Bengal 82%, F1 0.9083).",
            "CFG 15 najsłabsze (75%,\npiramidy). Steps=5: 79%.\n"
            "Test DDIM: 77.3% ± 2.8%\n(+8.7 pp nad oversample).",
            "Estetyka dla oka ≠ zysk\nCNN. DDIM zbija błędy\n"
            "R.Blue (16→8), zostaje\nBengal (21) → Meeting 3.",
        ),
        (
            "M3: img2img & IP-Adapter",
            "Czy warunkowanie 15\nzdjęciami treningowymi\nnaprawi cętki (Bengala)?",
            "• img2img: strength\n  0.3, 0.5, 0.7, 0.9\n"
            "• IP-Adapter: scale\n  0.3, 0.5, 0.7, 1.0 (ddim)",
            "Pełny sweep bliskości;\ndo testu wybrano słabe\n"
            "kotwiczenie w obu trybach:\nstrength=0.9 i ip=0.3.",
            "img2img rośnie: 72→78%\nIP-Adapter spada: 74→71%\n"
            "Bliskie kopie powielają\npodpisy ©Chanan. Test: 76%.",
            "Im dalej od 15 zdjęć, tym\nlepiej: kotwiczenie dusi\n"
            "nowe pozy i kadry.\n→ Meeting 4: edycja teł.",
        ),
        (
            "M4: Inpainting & Outpainting",
            "Czy CNN potrzebuje\nnowych kotów, czy tylko\nnowych teł dla 14 Mau?",
            "• Inpaint: 1 stałe tło vs\n  6 różnych teł (14 źródeł)\n"
            "• Outpaint: oddalenie\n  1.25x, 1.5x, 2.0x",
            "Test hipotezy skrótu tła\n(1 vs 6 scen) oraz skali\n"
            "kota w kadrze 224px.\nTest: 6-scen i 1.25x.",
            "1 tło = skrót (67% val).\n6 teł: 71% val / 73.3% test\n"
            "(F1 0.876). Outpaint:\nregresja 66.7% + ramki.",
            "Same tła nie wystarczą,\na outpaint szkodzi (<M1).\n"
            "CNN potrzebuje NOWYCH\nkotów i póz (jak w T2I).",
        ),
        (
            "Finał: Test 8 Zwycięzców",
            "Czy ranking walidacyjny\nutrzyma się na 240\nzdjęciach testowych?",
            "• Porównanie 8 zamrożonych\n  modeli na zbiorze test\n"
            "  (5 seedów + koszt GPU\n  i odrzuty NSFW)",
            "Rekomendacja: USE dla\nczystego T2I (ddim) +\n"
            "korekta promptu ('bronze'\ni 'tabby' do usunięcia).",
            "100% zgodności rankingu.\n#1 DDIM: 77.3% (F1 0.895)\n"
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
                    cx + 0.007,
                    ry + box_h - 0.010,
                    stage_lbl,
                    ha="left",
                    va="top",
                    fontsize=8.1,
                    fontweight="bold",
                    color=col,
                    zorder=4,
                )
                ax.text(
                    cx + 0.007,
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


def new_slide(
    badge: str,
    badge_color: str,
    method_title: str,
    mechanism_subtitle: str,
    slide_num: int,
    total_slides: int,
):
    fig = plt.figure(figsize=(13.33, 7.5), dpi=180)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Top dark header banner
    banner = mpatches.Rectangle((0, 0.875), 1, 0.125, facecolor=NAVY, zorder=1)
    ax.add_patch(banner)

    # Colored stage/method pill badge on top-left
    pill_w = max(0.115, len(badge) * 0.0085 + 0.022)
    pill = mpatches.FancyBboxPatch(
        (0.035, 0.940),
        pill_w,
        0.040,
        boxstyle="round,pad=0.003,rounding_size=0.008",
        facecolor=badge_color,
        edgecolor="white",
        linewidth=1.0,
        transform=ax.transAxes,
        zorder=3,
    )
    ax.add_patch(pill)
    ax.text(
        0.035 + pill_w / 2,
        0.960,
        badge,
        fontsize=10.2,
        fontweight="bold",
        color="white",
        ha="center",
        va="center",
        zorder=4,
    )

    # Main Method Title next to pill
    ax.text(
        0.035 + pill_w + 0.015,
        0.960,
        method_title,
        fontsize=15.5,
        fontweight="bold",
        color="white",
        va="center",
        zorder=3,
    )

    # Subtitle explaining how the method works / parameters tested
    ax.text(
        0.035,
        0.903,
        mechanism_subtitle,
        fontsize=10.2,
        color="#E2E8F0",
        va="center",
        zorder=3,
    )

    # Footer
    ax.plot([0.035, 0.965], [0.048, 0.048], color="#E2E8F0", lw=0.9)
    ax.text(
        0.035,
        0.024,
        "Bartłomiej Cichy  |  Synthetic Data Generation with Diffusion Models  "
        "|  Oxford-IIIT Pet (Egyptian Mau, budżet +55, EfficientNet-B0, 5 seedów)",
        fontsize=8.3,
        color=SLATE,
        va="center",
    )
    ax.text(
        0.965,
        0.024,
        f"Slajd {slide_num} / {total_slides}",
        fontsize=8.6,
        fontweight="bold",
        color=NAVY,
        va="center",
        ha="right",
    )
    return fig, ax


def add_decision_cards(
    ax,
    items: list[tuple[str, str, float]],
    x: float = 0.035,
    w: float = 0.445,
    y_start: float = 0.850,
    gap: float = 0.012,
    wrap_width: int = 55,
    font_size: float = 8.8,
):
    """Draw readable decision cards with bullet points."""
    y_cursor = y_start
    colors = {
        "PROBLEM": ("#FFF5F5", RED),
        "ROZWAŻANE OPCJE": ("#FFFAF0", AMBER),
        "DECYZJA I UZASADNIENIE": ("#EBF8FF", BLUE),
        "WYNIK DOŚWIADCZENIA": ("#F0FFF4", GREEN),
        "WNIOSEK": ("#F7FAFC", NAVY),
    }
    for label, text, h in items:
        bg, col = colors[label]
        draw_rounded_box(
            ax, x, y_cursor - h, w, h, facecolor=bg, edgecolor=col, lw=1.35
        )
        ax.text(
            x + 0.013,
            y_cursor - 0.011,
            label,
            fontsize=9.1,
            fontweight="bold",
            color=col,
            va="top",
            zorder=3,
        )
        wrapped_lines = []
        for raw_line in text.split("\n"):
            sub_indent = "  " if raw_line.startswith("• ") else ""
            wrapped_lines.extend(
                textwrap.wrap(raw_line, width=wrap_width, subsequent_indent=sub_indent)
                or [""]
            )
        ax.text(
            x + 0.013,
            y_cursor - 0.034,
            "\n".join(wrapped_lines),
            fontsize=font_size,
            color="#1A202C",
            va="top",
            linespacing=1.25,
            zorder=3,
        )
        y_cursor -= h + gap


def place_img(fig, rect: list[float], img_path: str, caption: str = ""):
    ax_img = fig.add_axes(rect)
    ax_img.imshow(mpimg.imread(img_path))
    ax_img.axis("off")
    if caption:
        wrapped_cap = textwrap.fill(caption, width=76)
        fig.text(
            rect[0] + rect[2] / 2,
            rect[1] - 0.006,
            wrapped_cap,
            ha="center",
            va="top",
            fontsize=8.3,
            style="italic",
            color="#2D3748",
            linespacing=1.20,
        )


def build_slides_pdf() -> None:
    total = 10
    with PdfPages(SLIDES_PDF_PATH) as pdf:
        # =====================================================================
        # SLIDE 1: Project Setup & Map of Methods Across Meetings 1-4
        # =====================================================================
        fig, ax = new_slide(
            "START PROJEKTU",
            BLUE,
            "Przegląd Metod i Stały Protokół Eksperymentalny",
            "Pytanie badawcze: Czy obrazy z modeli dyfuzyjnych poprawią rozpoznawanie "
            "Egyptian Mau bez psucia pozostałych 7 ras?",
            1,
            total,
        )

        # Protocol summary box on top
        draw_rounded_box(
            ax, 0.035, 0.675, 0.93, 0.175, facecolor=LIGHT_BG, edgecolor=NAVY, lw=1.4
        )
        ax.text(
            0.052,
            0.830,
            "STAŁE WARUNKI EKSPERYMENTU (IDENTYCZNE DLA WSZYSTKICH METOD):",
            fontsize=10.5,
            fontweight="bold",
            color=NAVY,
            va="top",
        )
        proto_text = (
            "• Zbiór danych (Oxford-IIIT Pet, 8 ras kotów): 7 ras większościowych ma "
            "po 70 zdjęć treningowych, a rasa mniejszościowa Egyptian Mau ma tylko "
            "15 zdjęć.\n"
            "• Stały budżet (+55 zdjęć): każda badana metoda dokłada dokładnie 55 "
            "przykładów Egyptian Mau (wyrównanie do 70 zdjęć na każdą rasę).\n"
            "• Klasyfikator i powtarzalność: EfficientNet-B0 (8 epok), każdy "
            "eksperyment powtórzony na 5 ziarnach losowych (seeds 0–4; łącznie 25 "
            "przebiegów = 125 modeli).\n"
            "• Rygor selekcji: wszystkie decyzje o wyborze parametrów i pul zapadają "
            "na walidacji (160 zdjęć). Zamrożeni zwycięzcy są testowani raz na "
            "zbiorze testowym (240 zdjęć)."
        )
        ax.text(
            0.052,
            0.796,
            proto_text,
            fontsize=9.2,
            color="#1A202C",
            va="top",
            linespacing=1.35,
        )

        # 4 Meeting Method Cards across bottom
        meeting_cards = [
            (
                "MEETING 1",
                "#2B6CB0",
                "Metody klasyczne\n(bez modeli dyfuzyjnych)",
                "• Real (15 zdjęć, brak zmian)\n"
                "• Oversampling (powielanie)\n"
                "• Augmentacja (geometria,\n"
                "  kontrast, ostrość, blur)\n\n"
                "Cel: wyznaczyć sufit tego,\n"
                "co da się wycisnąć z samych\n"
                "15 oryginalnych fotografii.",
            ),
            (
                "MEETING 2",
                "#6B46C1",
                "Text-to-Image (T2I)\n(Stable Diffusion 1.5)",
                "• Generacja zupełnie nowych\n"
                "  kotów wyłącznie z tekstu\n"
                "• Badane osie (1 naraz):\n"
                "  - prompty (1 vs 4 sceny)\n"
                "  - kroki: steps ∈ {5, 10, 30}\n"
                "  - siła tekstu: CFG ∈ {2, 7.5, 15}\n"
                "  - sampler: DPM, Euler, DDIM",
            ),
            (
                "MEETING 3",
                "#2F855A",
                "Generacja ze zdjęć\n(img2img & IP-Adapter)",
                "• Start z 15 prawdziwych\n"
                "  zdjęć treningowych Mau:\n"
                "• img2img: zaszumianie\n"
                "  pikseli zdjęcia (strength\n"
                "  0.3 → 0.9)\n"
                "• IP-Adapter: cechy obrazu\n"
                "  w CLIP (scale 0.3 → 1.0)",
            ),
            (
                "MEETING 4",
                "#C05621",
                "Edycja zdjęć\n(Inpainting & Outpainting)",
                "• Kot z oryginału zostaje,\n"
                "  zmienia się otoczenie:\n"
                "• Inpainting (maska trimap):\n"
                "  podmiana samego tła\n"
                "  (1 stałe tło vs 6 różnych)\n"
                "• Outpainting: pomniejszenie\n"
                "  i domalowanie boków (1.25–2x)",
            ),
        ]

        card_w = 0.218
        card_gap = 0.019
        for idx, (m_badge, m_col, m_head, m_body) in enumerate(meeting_cards):
            cx = 0.035 + idx * (card_w + card_gap)
            draw_rounded_box(
                ax,
                cx,
                0.085,
                card_w,
                0.555,
                facecolor="#FFFFFF",
                edgecolor=m_col,
                lw=1.8,
            )
            hdr = mpatches.FancyBboxPatch(
                (cx + 0.012, 0.585),
                card_w - 0.024,
                0.038,
                boxstyle="round,pad=0.002,rounding_size=0.006",
                facecolor=m_col,
                edgecolor=m_col,
                transform=ax.transAxes,
                zorder=3,
            )
            ax.add_patch(hdr)
            ax.text(
                cx + card_w / 2,
                0.604,
                m_badge,
                fontsize=9.8,
                fontweight="bold",
                color="white",
                ha="center",
                va="center",
                zorder=4,
            )
            ax.text(
                cx + 0.012,
                0.562,
                m_head,
                fontsize=10.2,
                fontweight="bold",
                color=NAVY,
                va="top",
                linespacing=1.25,
                zorder=3,
            )
            ax.text(
                cx + 0.012,
                0.482,
                m_body,
                fontsize=8.9,
                color="#2D3748",
                va="top",
                linespacing=1.32,
                zorder=3,
            )

        pdf.savefig(fig)
        plt.close(fig)

        # =====================================================================
        # SLIDE 2: Full Decision Flowchart
        # =====================================================================
        fig, _ax = new_slide(
            "MAPA DECYZJI",
            NAVY,
            "Pełny Schemat Decyzji Projektowych (Meetings 1–4 → Finał)",
            "Każdy wiersz łączy zastosowaną metodę z napotkanym problemem, podjętą "
            "decyzją, wynikiem liczbowym i wnioskiem na kolejny etap",
            2,
            total,
        )
        place_img(fig, [0.022, 0.058, 0.956, 0.808], str(FLOWCHART_PATH))
        pdf.savefig(fig)
        plt.close(fig)

        # =====================================================================
        # SLIDE 3: MEETING 1 - Real, Oversampling, Classical Augmentation
        # =====================================================================
        fig, ax = new_slide(
            "MEETING 1",
            BLUE,
            "Metody Klasyczne: Dane Niezbalansowane, Oversampling i Augmentacja",
            "Mechanizm: Powielanie 15 zdjęć treningowych (oversample) oraz klasyczne "
            "przekształcenia obrazu PIL/torchvision (augment) bez modeli dyfuzyjnych",
            3,
            total,
        )
        add_decision_cards(
            ax,
            [
                (
                    "PROBLEM",
                    "• Przy 15 zdjęciach Mau (m1-real) test recall wynosi tylko 50.7% "
                    "(74/150 błędów: 45 mylone z cętkowanym Bengalem, 25 z Russian "
                    "Blue).\n"
                    "• Pierwsza wersja augmentacji (m1-augment v1) dała zaledwie +2.0 "
                    "pp "
                    "nad zwykły oversampling (69.0% vs 67.0% na walidacji).",
                    0.155,
                ),
                (
                    "ROZWAŻANE OPCJE",
                    "• Opcja A: Zostawić m1-augment v1 i od razu przejść do dyfuzji.\n"
                    "• Opcja B: Sprawdzić kod train.py, znaleźć przyczynę słabego "
                    "działania v1 i zbudować poprawione m1-augment-v2.",
                    0.134,
                ),
                (
                    "DECYZJA I UZASADNIENIE",
                    "• Inspekcja train.py wykazała, że każda metoda dostaje już "
                    "RandomResizedCrop, Flip i ColorJitter(0.15). Wersja v1 dokładała "
                    "drugi ColorJitter z hue=0.05 (psując barwę futra) i czarne rogi.\n"
                    "• W m1-augment-v2 dałem RandomAffine(fill=128) + "
                    "kontrast/ostrość/blur (ocenione tylko na walidacji, "
                    "by nie wybierać pod zbiór testowy).",
                    0.180,
                ),
                (
                    "WYNIK DOŚWIADCZENIA",
                    "• Walidacja Mau: 48.0% (real) → 67.0% (oversample) → 69.0% (v1) "
                    "→ 72.0% ± 2.7% (v2 — rozrzut między seedami spadł z 6.5% do "
                    "2.7%).",
                    0.110,
                ),
                (
                    "WNIOSEK",
                    "• Usunięcie konfliktu hue/rogów ustabilizowało trening, ale ~72% "
                    "to sufit 15 tych samych kotów → potrzebna generacja nowych kotów.",
                    0.106,
                ),
            ],
            gap=0.011,
            font_size=8.6,
        )

        # Mini table of M1 numbers on top-right
        draw_slide_table(
            fig,
            [0.495, 0.655, 0.475, 0.195],
            [
                "Metoda (Meeting 1)",
                "Val Mau ± SD",
                "Test Mau ± SD",
                "Test Macro-F1",
                "Błędy Mau",
            ],
            [
                [
                    "m1-real (15 zdjęć)",
                    "48.0% ± 7.6%",
                    "50.7% ± 8.0%",
                    "0.8576",
                    "74 / 150",
                ],
                [
                    "m1-oversample (+55)",
                    "67.0% ± 5.7%",
                    "68.7% ± 1.8%",
                    "0.8798",
                    "47 / 150",
                ],
                [
                    "m1-augment v1 (+55)",
                    "69.0% ± 6.5%",
                    "70.7% ± 5.5%",
                    "0.8789",
                    "44 / 150",
                ],
                [
                    "m1-augment-v2 (popr.)",
                    "72.0% ± 2.7%",
                    "tylko walid.",
                    "val: 0.8953",
                    "—",
                ],
            ],
            col_widths=[0.28, 0.20, 0.20, 0.17, 0.15],
            highlight_rows={2, 3},
            font_size=8.2,
            row_scale=1.35,
        )
        place_img(
            fig,
            [0.495, 0.355, 0.475, 0.290],
            "evidence/m1_mau_recall.png",
        )
        place_img(
            fig,
            [0.495, 0.060, 0.475, 0.285],
            "evidence/m1_mau_misclassifications.png",
        )
        pdf.savefig(fig)
        plt.close(fig)

        # =====================================================================
        # SLIDE 4: MEETING 2 (Part 1) - Text-to-Image: Prompts & Visual Failures
        # =====================================================================
        fig, ax = new_slide(
            "MEETING 2 (1/2)",
            PURPLE,
            "Metoda: Text-to-Image (Stable Diffusion 1.5) — Prompty i Błędy Obrazów",
            "Mechanizm: Generacja nowych obrazów 512×512 od zera wyłącznie z opisu "
            "tekstowego (pula 110 obrazów, losowanie 55 do każdego seeda)",
            4,
            total,
        )
        add_decision_cards(
            ax,
            [
                (
                    "PROBLEM",
                    "• Jak sformułować opis tekstowy rasy Egyptian Mau w SD 1.5, aby "
                    "uzyskać zróżnicowane tła i odmiany umaszczenia bez monotonii?",
                    0.120,
                ),
                (
                    "ROZWAŻANE OPCJE",
                    "• Pula basic (1 prosty prompt): 'a photo of an Egyptian Mau "
                    "cat'.\n"
                    "• Pula m2-base (4 rozbudowane prompty): silver/wooden floor, "
                    "bronze spotted/garden, silver tabby/sofa, spotted "
                    "grey/windowsill.",
                    0.145,
                ),
                (
                    "DECYZJA I UZASADNIENIE",
                    "• Przyjąłem 4 rozbudowane prompty jako stałą bazę m2-base do "
                    "dalszych eksperymentów (zmiana dokładnie 1 parametru naraz) "
                    "i porównałem je z 1 prostym promptem przy CFG=7.5, steps=30, DPM.",
                    0.150,
                ),
                (
                    "WYNIK DOŚWIADCZENIA",
                    "• Oba podejścia mocno pobiły M1 (+9–10 pp), ale 4 bogate prompty "
                    "wypadły minimalnie gorzej (78.0% val, F1 0.9032) niż 1 prosty "
                    "prompt (79.0% val, F1 0.9060).\n"
                    "• Diagnoza na zdjęciach obok: fraza 'bronze spotted' wygenerowała "
                    "rozety Bengala (#0001), a 'silver tabby' pasy zebry (#0018).",
                    0.185,
                ),
                (
                    "WNIOSEK",
                    "• W SD 1.5 słowa 'bronze' i 'tabby' mają silniejszy priorytet dla "
                    "Bengala i pręgowanych kotów niż dla rzadkiego Mau.",
                    0.115,
                ),
            ],
            gap=0.012,
            font_size=8.6,
        )
        place_img(
            fig,
            [0.495, 0.115, 0.480, 0.725],
            "evidence/m2_failure_examples.png",
            "Przykłady błędów wykrytych na contact sheetach Meetingu 2: "
            "rozety Bengala (#0001), pasy zebry (#0018), brak głowy i neonowy szum "
            "przy 5 krokach (#0015, #0017), rozmycie rasy przy CFG=2 (#0016), "
            "piramida w Gizie przy CFG=15 (#0003) oraz blokada filtra NSFW (#0072).",
        )
        pdf.savefig(fig)
        plt.close(fig)

        # =====================================================================
        # SLIDE 5: MEETING 2 (Part 2) - Text-to-Image: Sweeps & Test Result
        # =====================================================================
        fig, ax = new_slide(
            "MEETING 2 (2/2)",
            PURPLE,
            "Metoda: Text-to-Image (SD 1.5) — Parametry Samplera i Wybór Puli",
            "Badane parametry (po 1 naraz względem m2-base): Kroki steps ∈ {5, 10, "
            "30}  "
            "|  Siła tekstu CFG ∈ {2, 7.5, 15}  |  Sampler ∈ {DPM, Euler, DDIM}",
            5,
            total,
        )
        add_decision_cards(
            ax,
            [
                (
                    "PROBLEM",
                    "• Który parametr SD 1.5 realnie pomaga sieci CNN? Na walidacji "
                    "dwie skrajnie różne pule zremisowały na 1. miejscu (82.0% Mau): "
                    "m2-guidance-2 (CFG=2) oraz m2-scheduler-ddim (DDIM, CFG=7.5).",
                    0.145,
                ),
                (
                    "ROZWAŻANE OPCJE",
                    "• Wybrać ostro wyglądające CFG=15? Wybrać CFG=2 (82% Mau)? "
                    "Czy wybrać sampler DDIM (82% Mau) po analizie pozostałych 7 ras?",
                    0.115,
                ),
                (
                    "DECYZJA I UZASADNIENIE",
                    "• Odrzuciłem CFG=15: ostry kontrast CGI + piramidy dały najgorszy "
                    "wynik w grupie T2I (75.0% val). Z kolei 5 kroków mimo deformacji "
                    "dało aż 79.0% (CNN uczy się lokalnej tekstury cętek).\n"
                    "• Rozstrzygnięcie remisu 82.0%: CFG=2 zepsuło walidacyjny recall "
                    "Bengala z 83.0% na 77.0% (-6 pp, dryf rasy). Wybrałem "
                    "m2-scheduler-ddim (Bengal 82.0%, najwyższe Macro-F1: 0.9083).",
                    0.205,
                ),
                (
                    "WYNIK DOŚWIADCZENIA",
                    "• Test m2-scheduler-ddim: 77.3% ± 2.8% Mau recall (+8.7 pp nad "
                    "oversample, +6.7 pp nad augment), Macro-F1: 0.8951.\n"
                    "• Błędy Russian Blue spadły o połowę (16 → 8), Bengal: 21.",
                    0.135,
                ),
                (
                    "WNIOSEK",
                    "• Kontrola Macro-F1 uchroniła przed degradacją Bengala. Aby zbić "
                    "pozostałe 21 błędów Bengala, w M3 testujemy start z prawdziwych "
                    "zdjęć.",
                    0.115,
                ),
            ],
            gap=0.011,
            font_size=8.5,
        )

        draw_slide_table(
            fig,
            [0.495, 0.625, 0.480, 0.225],
            ["Pula T2I (Meeting 2)", "Zmiana", "Val Mau", "Val Bengal", "Val Macro-F1"],
            [
                ["pool-mau-basic", "1 prosty prompt", "79.0%", "85.0%", "0.9060"],
                ["m2-base", "4 prompty, DPM, CFG 7.5", "78.0%", "83.0%", "0.9032"],
                [
                    "m2-steps-5 / steps-10",
                    "steps = 5 / 10",
                    "79% / 78%",
                    "81% / 81%",
                    "0.9018 / .9008",
                ],
                [
                    "m2-guidance-15",
                    "CFG = 15 (piramidy/CGI)",
                    "75.0%",
                    "83.0%",
                    "0.8968",
                ],
                [
                    "m2-guidance-2",
                    "CFG = 2 (dryf rasy)",
                    "82.0%",
                    "77.0% (!)",
                    "0.9007",
                ],
                [
                    "m2-scheduler-ddim",
                    "sampler = DDIM (Wybrany)",
                    "82.0%",
                    "82.0%",
                    "0.9083",
                ],
            ],
            col_widths=[0.28, 0.30, 0.13, 0.14, 0.15],
            highlight_rows={5},
            font_size=7.8,
            row_scale=1.22,
        )
        place_img(
            fig,
            [0.495, 0.335, 0.480, 0.280],
            "evidence/m2_sweeps.png",
        )
        place_img(
            fig,
            [0.495, 0.060, 0.480, 0.265],
            "evidence/m2_test_vs_baselines.png",
        )
        pdf.savefig(fig)
        plt.close(fig)

        # =====================================================================
        # SLIDE 6: MEETING 3 (Part 1) - img2img & IP-Adapter Mechanism & Visuals
        # =====================================================================
        fig, ax = new_slide(
            "MEETING 3 (1/2)",
            GREEN,
            "Metoda: Generacja ze Zdjęć Treningowych — img2img oraz IP-Adapter",
            "Różnica metod: img2img zaszumia piksele/latenty zdjęcia (strength)  |  "
            "IP-Adapter startuje z szumu i podaje cechy zdjęcia przez CLIP (scale)",
            6,
            total,
        )
        add_decision_cards(
            ax,
            [
                (
                    "PROBLEM",
                    "• W Meetingu 2 tekstowy prompt zostawił 21 błędów na klasie "
                    "Bengal.\n"
                    "• Hipoteza: czy startowanie z 15 prawdziwych zdjęć treningowych "
                    "Egyptian Mau zachowa autentyczny wzór cętek? Jak blisko "
                    "oryginałów "
                    "powinny być obrazy syntetyczne?",
                    0.165,
                ),
                (
                    "ROZWAŻANE OPCJE",
                    "• Tryb img2img (z samplerem DDIM): strength ∈ {0.3, 0.5, 0.7, "
                    "0.9} "
                    "(0.3 = 9 kroków, prawie kopia; 0.9 = 27 kroków, prawie nowy "
                    "obraz).\n"
                    "• Tryb IP-Adapter (DDIM, 30 kroków): scale ∈ {0.3, 0.5, 0.7, 1.0} "
                    "(0.3 = lekka sugestia wyglądu kota; 1.0 = silne wymuszenie "
                    "zdjęcia).",
                    0.175,
                ),
                (
                    "WYNIK DOŚWIADCZENIA",
                    "• Inspekcja wizualna siatki obok ujawnia pułapkę bliskości:\n"
                    "  1) Przy img2img strength=0.3 (2. kolumna) model kopiuje ten sam "
                    "kadr, gładkie tło studyjne, a nawet podpis fotografa ©Chanan!\n"
                    "  2) Przy strength=0.7–0.9 znikają napisy i powstają nowe "
                    "wnętrza.\n"
                    "  3) W IP-Adapter scale=0.3 (5. kolumna) daje naturalne nowe pozy "
                    "na parapecie i w pokoju, natomiast scale=1.0 (6. kolumna) z "
                    "powrotem "
                    "zamraża kota w sztywnym, studyjnym profilu na gładkim tle.",
                    0.265,
                ),
                (
                    "WNIOSEK",
                    "• Zbyt silne trzymanie się zdjęcia źródłowego (niskie strength "
                    "lub "
                    "wysokie IP-scale) powiela dokładnie te same 15 kadrów z treningu.",
                    0.125,
                ),
            ],
            gap=0.015,
            font_size=8.6,
        )
        place_img(
            fig,
            [0.492, 0.115, 0.485, 0.725],
            "evidence/m3_proximity_grid.png",
            "Porównanie tego samego zdjęcia źródłowego (1. kolumna) dla rosnącego "
            "img2img strength (0.3 → 0.7 → 0.9) oraz IP-Adapter scale (0.3 → 1.0).",
        )
        pdf.savefig(fig)
        plt.close(fig)

        # =====================================================================
        # SLIDE 7: MEETING 3 (Part 2) - img2img & IP-Adapter Metrics & Test
        # =====================================================================
        fig, ax = new_slide(
            "MEETING 3 (2/2)",
            GREEN,
            "Wyniki img2img oraz IP-Adapter — Wybór Modeli i Weryfikacja Testowa",
            "Obie metody badane w 4 punktach (po 5 seedów = 40 modeli); na zbiór "
            "testowy trafia najlepszy wariant img2img oraz najlepszy IP-Adapter",
            7,
            total,
        )
        add_decision_cards(
            ax,
            [
                (
                    "DECYZJA I UZASADNIENIE",
                    "• Wykresy walidacyjne (obok u góry) idą w przeciwnych kierunkach, "
                    "ale dowodzą dokładnie tej samej reguły:\n"
                    "  - img2img ROŚNIE, gdy oddalamy się od zdjęcia: 72% → 76% → 77% "
                    "→ 78%.\n"
                    "  - IP-Adapter SPADA, gdy wzmacniamy zdjęcie: 74% → 73% → 71% → "
                    "71%.\n"
                    "• Do testu wybrałem warianty najsłabiej uwiązane do oryginałów: "
                    "m3-strength-0.9 (78.0% val) oraz m3-ip-0.3 (74.0% val).",
                    0.225,
                ),
                (
                    "WYNIK DOŚWIADCZENIA",
                    "• Na zbiorze testowym oba modele pokonały klasyczną augmentację "
                    "(+5.3 pp oraz +4.7 pp) i zmniejszyły błędy Bengala z 21 do 19.\n"
                    "• Oba przegrały jednak z czystym T2I z Meetingu 2 (76.0% i 75.3% "
                    "wobec 77.3% dla DDIM), bo wzrosły pomyłki z Russian Blue (8 → "
                    "10/11).",
                    0.180,
                ),
                (
                    "WNIOSEK",
                    "• Nowe pozy i kadry z czystego T2I dają klasyfikatorowi więcej "
                    "niż "
                    "wierność 15 zdjęciom.\n"
                    "• Otwarte pytanie na Meeting 4: czy problemem tych 15 zdjęć były "
                    "tylko ich studyjne tła, czy sama mała liczba kotów?",
                    0.165,
                ),
            ],
            y_start=0.845,
            gap=0.018,
            font_size=8.7,
        )

        # Mini table on bottom-left for instant reading of M3 numbers
        draw_slide_table(
            fig,
            [0.035, 0.065, 0.445, 0.165],
            [
                "Wybrany Model",
                "Val Mau",
                "Test Mau ± SD",
                "Test F1",
                "Błędy (Bengal/R.Blue)",
            ],
            [
                [
                    "M2: T2I (ddim) [punkt odn.]",
                    "82.0%",
                    "77.3% ± 2.8%",
                    "0.8951",
                    "34 (21 / 8)",
                ],
                [
                    "M3: img2img (strength=0.9)",
                    "78.0%",
                    "76.0% ± 2.8%",
                    "0.8917",
                    "36 (19 / 10)",
                ],
                [
                    "M3: IP-Adapter (scale=0.3)",
                    "74.0%",
                    "75.3% ± 3.0%",
                    "0.8864",
                    "37 (19 / 11)",
                ],
            ],
            col_widths=[0.33, 0.12, 0.20, 0.13, 0.22],
            highlight_rows={1, 2},
            font_size=7.9,
            row_scale=1.35,
        )

        place_img(
            fig,
            [0.495, 0.465, 0.480, 0.385],
            "evidence/m3_sweeps.png",
        )
        place_img(
            fig,
            [0.495, 0.075, 0.480, 0.365],
            "evidence/m3_test_vs_m1_m2.png",
        )
        pdf.savefig(fig)
        plt.close(fig)

        # =====================================================================
        # SLIDE 8: MEETING 4 - Photo Editing: Inpainting & Outpainting
        # =====================================================================
        fig, ax = new_slide(
            "MEETING 4",
            AMBER,
            "Metoda: Edycja Zdjęć Treningowych — Inpainting Tła oraz Outpainting",
            "Mechanizm: Zachowanie 100% prawdziwych pikseli kota i przemalowanie tła "
            "z maski trimap (Inpainting, 14 źródeł) lub oddalenie kadru (Outpainting, "
            "1.25–2x)",
            8,
            total,
        )
        add_decision_cards(
            ax,
            [
                (
                    "PROBLEM",
                    "• Czy klasyfikator potrzebuje NOWYCH KOTÓW, czy wystarczą te same "
                    "prawdziwe koty z treningu umieszczone na nowych tłach?",
                    0.115,
                ),
                (
                    "ROZWAŻANE OPCJE",
                    "• Inpainting (SD-1.5-inpainting, 14 kotów — Egyptian_Mau_165 nie "
                    "ma "
                    "maski w trimapie): test 1 stałego tła (ławka z jesiennymi liśćmi) "
                    "kontra 6 różnych teł domowo-ogrodowych.\n"
                    "• Outpainting (15 kotów, 6 teł): skale oddalenia 1.25x, 1.5x, "
                    "2.0x.",
                    0.165,
                ),
                (
                    "DECYZJA I UZASADNIENIE",
                    "• Zestawiłem 1 tło z 6 tłami, aby zmierzyć zjawisko uczenia na "
                    "skróty (shortcut learning). Na zbiór testowy wybrałem liderów obu "
                    "trybów z walidacji: m4-backgrounds (6 teł) i m4-outpaint-1.25.",
                    0.145,
                ),
                (
                    "WYNIK DOŚWIADCZENIA",
                    "• 1 stałe tło = pułapka skrótu: 67.0% val (tyle co zwykły "
                    "oversample, "
                    "spadek F1 do 0.8788 — sieć uczyła się jesiennych liści zamiast "
                    "kota).\n"
                    "• 6 różnych teł: wzrost do 71.0% val / 73.3% test, ale F1 "
                    "(0.8761) "
                    "wciąż niższe niż bez dyfuzji; czasem 2. tułów kota (#0007).\n"
                    "• Outpainting = regresja: 67% → 65% → 62% val; na teście 66.7% "
                    "(gorzej od oversamplingu 68.7%) przez małego kota i ramki "
                    "(#0004).",
                    0.210,
                ),
                (
                    "WNIOSEK",
                    "• Rozstrzygnięcie: wymiana samego tła nie wystarcza, a "
                    "outpainting "
                    "szkodzi. Sieć potrzebuje nowych kotów i nowych póz (jak w T2I).",
                    0.115,
                ),
            ],
            gap=0.011,
            font_size=8.4,
        )

        draw_slide_table(
            fig,
            [0.495, 0.665, 0.480, 0.185],
            ["Metoda Edycji (M4)", "Ustawienie", "Val Mau", "Test Mau ± SD", "Test F1"],
            [
                [
                    "m4-background-one",
                    "Inpaint: 1 stałe tło (liście)",
                    "67.0%",
                    "— (odrzucony)",
                    "val: 0.8788",
                ],
                [
                    "m4-backgrounds",
                    "Inpaint: 6 różnych teł",
                    "71.0%",
                    "73.3% ± 5.3%",
                    "0.8761",
                ],
                [
                    "m4-outpaint-1.25",
                    "Outpaint: skala 1.25x",
                    "67.0%",
                    "66.7% ± 4.7%",
                    "0.8745",
                ],
                [
                    "m4-outpaint-1.5 / 2.0",
                    "Outpaint: skala 1.5x / 2.0x",
                    "65% / 62%",
                    "— (odrzucone)",
                    "val: .884/.879",
                ],
            ],
            col_widths=[0.26, 0.31, 0.12, 0.18, 0.13],
            highlight_rows={1, 2},
            font_size=7.9,
            row_scale=1.28,
        )
        place_img(
            fig,
            [0.495, 0.370, 0.480, 0.285],
            "evidence/m4_val_comparison.png",
        )
        place_img(
            fig,
            [0.495, 0.060, 0.480, 0.300],
            "evidence/m4_failure_examples.png",
        )
        pdf.savefig(fig)
        plt.close(fig)

        # =====================================================================
        # SLIDE 9: Synthesis of What Helped vs What Failed (Defense Cheat-Sheet)
        # =====================================================================
        fig, ax = new_slide(
            "SYNTEZA WNIOSKÓW",
            NAVY,
            "Co Pomogło, a Co Nie Przyniosło Efektu we Wszystkich Metodach (M1–M4)",
            "Zestawienie przyczynowo-skutkowe z 25 eksperymentów (125 wytrenowanych "
            "klasyfikatorów EfficientNet-B0)",
            9,
            total,
        )

        draw_rounded_box(
            ax, 0.035, 0.075, 0.450, 0.775, facecolor="#F0FFF4", edgecolor=GREEN, lw=1.7
        )
        ax.text(
            0.055,
            0.825,
            "CO POMOGŁO (I DLACZEGO ZADZIAŁAŁO)",
            fontsize=11.5,
            fontweight="bold",
            color=GREEN,
            va="top",
        )
        helped_text = (
            "1. [M1] Równomierny Oversampling (50.7% → 68.7% test, +18.0 pp)\n"
            "   Wyrównał wagę klasy mniejszościowej w funkcji straty (15 → 70).\n\n"
            "2. [M1] Naprawa augmentacji do v2 (69.0% → 72.0% val, SD 6.5% → 2.7%)\n"
            "   Usunięcie podwójnego ColorJitter(hue=0.05) i czarnych rogów\n"
            "   (fill=128) ustabilizowało kolor sierści i obcięło wariancję o "
            "połowę.\n\n"
            "3. [M2] Text-to-Image z samplerem DDIM (77.3% ± 2.8% test, F1 0.8951)\n"
            "   Dostarczyło zupełnie nowych kotów, kątów głowy i póz; wygrało na\n"
            "   wszystkich 5 seedach i zbiło pomyłki z Russian Blue o połowę "
            "(16→8).\n\n"
            "4. [M2] Selekcja puli po Macro-F1 i klasach sąsiednich (Bengal)\n"
            "   Pozwoliła odrzucić pozorne zwycięstwo CFG=2 (które psuło Bengala\n"
            "   z 83% na 77%) i dała 100% zgodności rankingu na zbiorze testowym.\n\n"
            "5. [M4] Inpainting na 6 różnych tłach zamiast 1 tła (67% → 71% val)\n"
            "   Zlikwidował wyuczony skrót pojedynczego tła (jesiennych liści)."
        )
        ax.text(
            0.055,
            0.775,
            helped_text,
            fontsize=8.8,
            color="#1A202C",
            va="top",
            linespacing=1.34,
        )

        draw_rounded_box(
            ax, 0.515, 0.075, 0.450, 0.775, facecolor="#FFF5F5", edgecolor=RED, lw=1.7
        )
        ax.text(
            0.535,
            0.825,
            "CO NIE ZADZIAŁAŁO (I JAKI WNIOSEK Z TEGO WYNIKA)",
            fontsize=11.5,
            fontweight="bold",
            color=RED,
            va="top",
        )
        failed_text = (
            "1. [M2] Wysokie CFG = 15 (spadek do 75.0% val — najsłabsze T2I)\n"
            "   Ostre dla oka obrazy miały sztuczny kontrast CGI i piramidy w tle\n"
            "   (#0003) — zwiększyło to lukę domenową względem prawdziwych zdjęć.\n\n"
            "2. [M2] Słowa 'bronze spotted' i 'silver tabby' w promptach (78% vs 79%)\n"
            "   Wywołały w SD 1.5 rozety Bengala (#0001) i pasy zebry (#0018),\n"
            "   przez co błędy Mau→Bengal na teście utrzymały się na poziomie 21.\n\n"
            "3. [M3] Silne trzymanie się zdjęć (img2img 0.3: 72%, IP-Adapter 1.0: "
            "71%)\n"
            "   Powielało 15 studyjnych kadrów, gładkie tła i znaki wodne (©Chanan),\n"
            "   ograniczając różnorodność póz potrzebną klasyfikatorowi.\n\n"
            "4. [M4] Inpainting na 1 stałym tle (67.0% val, spadek F1 do 0.8788)\n"
            "   Efekt Clever Hans: model kojarzył pomarańczowe liście z rasą Mau.\n\n"
            "5. [M4] Outpainting 1.25x–2.0x (66.7% test — poniżej oversamplingu)\n"
            "   Pomniejszył kota w oknie 224×224 i domalował ozdobne ramki obrazów."
        )
        ax.text(
            0.535,
            0.775,
            failed_text,
            fontsize=8.8,
            color="#1A202C",
            va="top",
            linespacing=1.34,
        )

        pdf.savefig(fig)
        plt.close(fig)

        # =====================================================================
        # SLIDE 10: FINAL TEST COMPARISON - Complete Table, Plot & Recommendation
        # =====================================================================
        fig, ax = new_slide(
            "FINAŁ (TEST)",
            GREEN,
            "Porównanie Końcowe Wszystkich Metod na Zbiorze Testowym (240 Zdjęć)",
            "100% zgodności rankingu walidacja → test  |  Pełna tabela wyników "
            "(5 seedów), kosztów GPU i rekomendacja końcowa",
            10,
            total,
        )

        place_img(
            fig,
            [0.030, 0.455, 0.940, 0.405],
            "evidence/final_test_comparison.png",
        )

        # Full readable table on bottom-left (58% width)
        draw_slide_table(
            fig,
            [0.035, 0.068, 0.575, 0.365],
            [
                "Miejsce i Metoda",
                "Spotkanie",
                "Val Mau",
                "Test Mau ± SD",
                "Test F1",
                "Zysk vs Oversample",
                "Koszt/NSFW",
            ],
            [
                [
                    "1. T2I (m2-scheduler-ddim)",
                    "M2 (T2I)",
                    "82.0%",
                    "77.3% ± 2.8%",
                    "0.8951",
                    "+8.7 pp (5/5 seedów)",
                    "6.0m / 1",
                ],
                [
                    "2. img2img (strength=0.9)",
                    "M3 (Zdjęcia)",
                    "78.0%",
                    "76.0% ± 2.8%",
                    "0.8917",
                    "+7.3 pp (5/5 seedów)",
                    "5.4m / 0",
                ],
                [
                    "3. IP-Adapter (scale=0.3)",
                    "M3 (Zdjęcia)",
                    "74.0%",
                    "75.3% ± 3.0%",
                    "0.8864",
                    "+6.7 pp (5/5 seedów)",
                    "6.0m / 0",
                ],
                [
                    "4. Inpainting (6 różnych teł)",
                    "M4 (Edycja)",
                    "71.0%",
                    "73.3% ± 5.3%",
                    "0.8761",
                    "+4.7 pp (spadek F1)",
                    "5.9m / 0",
                ],
                [
                    "5. Augmentacja klasyczna",
                    "M1 (Baza)",
                    "69.0%",
                    "70.7% ± 5.5%",
                    "0.8789",
                    "+2.0 pp",
                    "0m / —",
                ],
                [
                    "6. Oversampling klasyczny",
                    "M1 (Baza)",
                    "67.0%",
                    "68.7% ± 1.8%",
                    "0.8798",
                    "0.0 pp (odniesienie)",
                    "0m / —",
                ],
                [
                    "7. Outpainting (scale=1.25)",
                    "M4 (Edycja)",
                    "67.0%",
                    "66.7% ± 4.7%",
                    "0.8745",
                    "-2.0 pp (regresja)",
                    "5.9m / 2",
                ],
                [
                    "8. Real (niezbalansowany)",
                    "M1 (Baza)",
                    "48.0%",
                    "50.7% ± 8.0%",
                    "0.8576",
                    "-18.0 pp",
                    "0m / —",
                ],
            ],
            col_widths=[0.25, 0.13, 0.09, 0.155, 0.095, 0.17, 0.11],
            highlight_rows={0},
            font_size=7.4,
            row_scale=1.24,
        )

        # Recommendation card on bottom-right (37% width)
        draw_rounded_box(
            ax, 0.625, 0.075, 0.340, 0.350, facecolor="#F0FFF4", edgecolor=GREEN, lw=1.6
        )
        ax.text(
            0.640,
            0.405,
            "REKOMENDACJA KOŃCOWA: USE (T2I + DDIM)",
            fontsize=10.0,
            fontweight="bold",
            color=GREEN,
            va="top",
        )
        rec_box_txt = (
            "• Najlepsza metoda: Nieuwarunkowane\n"
            "  Text-to-Image (m2-scheduler-ddim).\n"
            "• Dlaczego wygrywa: Dostarcza nowe\n"
            "  koty i pozy bez psucia pozostałych 7\n"
            "  ras (najwyższe Macro-F1: 0.8951,\n"
            "  o połowę mniejsze SD: 2.8% vs 5.5%).\n"
            "• Niski koszt: ~6 min na RTX 4060\n"
            "  (~3.26 GB VRAM), tylko 1/110 NSFW.\n"
            "• Następny krok (rewizja promptu):\n"
            "  Usunąć słowa 'bronze' i 'tabby' oraz\n"
            "  dodać 'rosettes, stripes' do negative\n"
            "  promptu, by zbić 21 błędów Bengala."
        )
        ax.text(
            0.640,
            0.368,
            rec_box_txt,
            fontsize=8.5,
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
