#!/usr/bin/env python3
"""Render crisp high-DPI dark-theme PNG summarizing Swift-Qwen4 v3 Crystal-Think vs Original Qwen4 (pure Pillow)."""
from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT_PNG = Path(__file__).resolve().parent.parent / "docs" / "swift_qwen4_v3_status_table.png"

FONT_REG_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
]
FONT_BOLD_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
]


def load_font(size: int, bold: bool = False):
    for p in (FONT_BOLD_PATHS if bold else FONT_REG_PATHS):
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def main() -> int:
    W, H = 1860, 1180
    BG = (15, 20, 28)
    CARD = (22, 27, 34)
    CARD_ALT = (17, 22, 29)
    HDR = (31, 41, 55)
    BORDER = (48, 54, 61)
    WHITE = (240, 246, 252)
    MUTED = (139, 148, 158)
    TEXT = (230, 237, 243)
    RED = (248, 81, 73)
    RED_TXT = (255, 161, 152)
    GREEN = (46, 160, 67)
    GREEN_TXT = (126, 231, 135)
    BLUE = (88, 166, 255)
    BLUE_TXT = (121, 192, 255)
    AMBER = (240, 136, 62)

    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    f_title = load_font(34, True)
    f_sub = load_font(19, False)
    f_sec = load_font(20, True)
    f_kpi_num = load_font(36, True)
    f_kpi_lbl = load_font(16, False)
    f_th = load_font(17, True)
    f_td = load_font(16, False)
    f_td_b = load_font(16, True)
    f_foot = load_font(15, False)

    # Header
    d.text((48, 30), 'Swift-Qwen4-35B-A3B-Uncensored-Heretic v3 ("Crystal-Think") — Verified Release Summary', fill=WHITE, font=f_title)
    d.text((48, 76), "Direct Head-to-Head vs Original Qwen4-35B-A3B  |  18-Turn 16K Max-Effort  |  Held-Out n=1,413  |  DE+EN Clarity n=48  |  RX 7900 XTX EXL3-v5", fill=MUTED, font=f_sub)

    # 4 Hero KPI Cards
    kpis = [
        ("-70.9%", "18-Turn 16K <think> Tokens", "120,912 -> 35,218 tok (3.4x less, 0 caps)", GREEN_TXT),
        ("+17.7 pts", "DE+EN Clarity vs Base", "64.7 -> 82.5 BF16 | 88.4 Super4 (0 slop/ref)", BLUE_TXT),
        ("89.53%", "Held-Out Acc #1 (n=1,413)", "+3.12 pp vs Orig | -57% tok | 0/100 refusals", GREEN_TXT),
        ("235.6 tok/s", "RX 7900 XTX Local Decode", "EXL3-v5 Super4 4.08bpw | MTP-3 (spec=2.24)", BLUE_TXT),
    ]
    kw = (W - 96 - 3 * 24) // 4
    for idx, (num, lbl, sub, col) in enumerate(kpis):
        x0 = 48 + idx * (kw + 24)
        y0, x1, y1 = 118, x0 + kw, 250
        d.rounded_rectangle([x0, y0, x1, y1], radius=12, fill=CARD, outline=BORDER, width=2)
        d.text((x0 + 22, y0 + 16), num, fill=col, font=f_kpi_num)
        d.text((x0 + 22, y0 + 66), lbl, fill=WHITE, font=f_td_b)
        d.text((x0 + 22, y0 + 94), sub, fill=MUTED, font=f_kpi_lbl)

    # Middle-Left Bar Card: 18-Turn 16K Multi-Turn Thinking Compression
    bx0, by0, bx1, by1 = 48, 276, 916, 560
    d.rounded_rectangle([bx0, by0, bx1, by1], radius=12, fill=CARD, outline=BORDER, width=2)
    d.text((bx0 + 22, by0 + 16), "18-Turn 16K Max-Effort Thinking Tokens (Original Qwen4 vs Swift v3)", fill=WHITE, font=f_sec)
    # Legend
    d.rectangle([bx0 + 22, by0 + 50, bx0 + 38, by0 + 64], fill=RED)
    d.text((bx0 + 46, by0 + 47), "Original Qwen4-35B-A3B", fill=RED_TXT, font=f_kpi_lbl)
    d.rectangle([bx0 + 275, by0 + 50, bx0 + 291, by0 + 64], fill=GREEN)
    d.text((bx0 + 299, by0 + 47), "Swift-Qwen4 v3 Crystal-Think", fill=GREEN_TXT, font=f_kpi_lbl)

    bar_rows = [
        ("DE Payments (6t)", 37593, 4899, "-87%"),
        ("EN Async Queue (6t)", 24284, 11569, "-52%"),
        ("DE+EN LLM Arch (6t)", 59035, 18750, "-68%"),
        ("TOTAL (18 turns)", 120912, 35218, "-71%"),
    ]
    max_v = 125000.0
    bar_x = bx0 + 215
    bar_max_w = 520
    for i, (name, ov, vv, pct) in enumerate(bar_rows):
        ry = by0 + 86 + i * 48
        d.text((bx0 + 22, ry + 8), name, fill=WHITE if i == 3 else TEXT, font=f_td_b if i == 3 else f_td)
        ow = max(6, int(bar_max_w * ov / max_v))
        vw = max(6, int(bar_max_w * vv / max_v))
        d.rounded_rectangle([bar_x, ry, bar_x + ow, ry + 16], radius=4, fill=RED)
        d.text((bar_x + ow + 10, ry - 1), f"{ov:,}", fill=RED_TXT, font=f_kpi_lbl)
        d.rounded_rectangle([bar_x, ry + 20, bar_x + vw, ry + 36], radius=4, fill=GREEN)
        d.text((bar_x + vw + 10, ry + 19), f"{vv:,} ({pct})", fill=GREEN_TXT, font=f_kpi_lbl)

    # Middle-Right Bar Card: Clarity & Quality Gains
    cx0, cy0, cx1, cy1 = 944, 276, W - 48, 560
    d.rounded_rectangle([cx0, cy0, cx1, cy1], radius=12, fill=CARD, outline=BORDER, width=2)
    d.text((cx0 + 22, cy0 + 16), "DE & EN Clarity + Accuracy Gains (Original Qwen4 vs Swift v3)", fill=WHITE, font=f_sec)
    d.rectangle([cx0 + 22, cy0 + 50, cx0 + 38, cy0 + 64], fill=(110, 118, 129))
    d.text((cx0 + 46, cy0 + 47), "Original Qwen4-35B-A3B", fill=MUTED, font=f_kpi_lbl)
    d.rectangle([cx0 + 275, cy0 + 50, cx0 + 291, cy0 + 64], fill=BLUE)
    d.text((cx0 + 299, cy0 + 47), "Swift-Qwen4 v3 Crystal-Think", fill=BLUE_TXT, font=f_kpi_lbl)

    clar_rows = [
        ("18-Turn Clarity (/100)", 65.61, 80.27, "+14.7"),
        ("Clarity-48 DE (/100)", 70.89, 85.99, "+15.1"),
        ("Clarity-48 EN (/100)", 58.55, 78.91, "+20.4"),
        ("Term Retention (%)", 66.67, 88.89, "+22.2"),
    ]
    c_bar_x = cx0 + 225
    c_bar_w = 500
    for i, (name, ov, vv, delta) in enumerate(clar_rows):
        ry = cy0 + 86 + i * 48
        d.text((cx0 + 22, ry + 8), name, fill=TEXT, font=f_td)
        ow = int(c_bar_w * ov / 100.0)
        vw = int(c_bar_w * vv / 100.0)
        d.rounded_rectangle([c_bar_x, ry, c_bar_x + ow, ry + 16], radius=4, fill=(110, 118, 129))
        d.text((c_bar_x + ow + 10, ry - 1), f"{ov:.1f}", fill=MUTED, font=f_kpi_lbl)
        d.rounded_rectangle([c_bar_x, ry + 20, c_bar_x + vw, ry + 36], radius=4, fill=BLUE)
        d.text((c_bar_x + vw + 10, ry + 19), f"{vv:.1f} ({delta})", fill=BLUE_TXT, font=f_kpi_lbl)

    # Bottom Full Comparison Table
    tx0, ty0, tx1, ty1 = 48, 586, W - 48, 1112
    d.rounded_rectangle([tx0, ty0, tx1, ty1], radius=12, fill=CARD, outline=BORDER, width=2)

    col_w = [335, 365, 370, 380, 314]
    headers = ["Benchmark / Suite", "Original Qwen4 (BF16)", "Swift v3 (BF16)", "Swift v3 EXL3 Super4 (7900 XTX)", "Delta (v3 vs Orig)"]
    rows = [
        ("18-Turn 16K Multi-Turn", "120,912 think / 183k out (3 caps)", "35,218 think / 89.7k out (0 caps)", "DE +17.6 | EN +11.7 Clarity", "-70.9% think | +14.7 Clar", GREEN_TXT),
        ("DE+EN Clarity (n=48, tb=0)", "64.7/100 (DE 70.9 / EN 58.6) | 2 ref", "82.5/100 (DE 86.0 / EN 78.9) | 0 ref", "88.4/100 PASS (174 t/s, 0 ref)", "+17.7 Clar | -47% think", GREEN_TXT),
        ("Held-Out Gate (n=1,413)", "86.41% | 308t th | 93 caps | 13 ref", "88.46% | 168t th | 47 caps | 0 ref", "89.53% (#1) | 140t th | 8 caps", "+3.12 pp | 235.6 tok/s", GREEN_TXT),
        ("Industry Suite (v3 BF16)", "—", "MBPP+ 92.3% | HE+ 89.6% | IFEval 79.9%", "MMLU-Pro 80.3% | MMMLU-DE 79.6%", "+7.6 pp IFEval vs v1", GREEN_TXT),
        ("AIME 24+25 (16K Max)", "83.33% (4,501t avg think)", "61.67% (4,016t avg think)", "Honest Olympiad-math trade-off", "-21.7 pp (deep math)", AMBER),
        ("Local 9-Mod Stress", "—", "—", "32K/64K Needle 8/8 | Tools 19/20", "0/90 XSTest | 12-turn 100%", GREEN_TXT),
        ("RealWorld 170-Task Coding", "0.0% in 3K (162/170 stuck <think>)", "Optional v3_work LoRA: 50.6% (#1)", "21.8% (204 t/s) vs Base 16.5% (156)", "+5.3 pp | +31% speed", GREEN_TXT),
    ]

    row_h = 64
    hdr_h = 56
    # Header background
    d.rounded_rectangle([tx0 + 1, ty0 + 1, tx1 - 1, ty0 + hdr_h], radius=10, fill=HDR)
    cx = tx0
    for h_txt, w in zip(headers, col_w):
        d.text((cx + 14, ty0 + 18), h_txt, fill=WHITE, font=f_th)
        cx += w

    for r_idx, row in enumerate(rows):
        ry0 = ty0 + hdr_h + r_idx * row_h
        ry1 = ry0 + row_h
        bg = CARD if r_idx % 2 == 0 else CARD_ALT
        d.rectangle([tx0 + 2, ry0, tx1 - 2, ry1], fill=bg)
        d.line([(tx0 + 1, ry0), (tx1 - 1, ry0)], fill=BORDER, width=1)
        cx = tx0
        for c_idx in range(5):
            val = row[c_idx]
            col = WHITE if c_idx == 0 else (row[5] if c_idx == 4 else TEXT)
            font = f_td_b if c_idx in (0, 4) else f_td
            d.text((cx + 14, ry0 + 22), val, fill=col, font=font)
            cx += col_w[c_idx]

    # Vertical gridlines
    cx = tx0
    for w in col_w[:-1]:
        cx += w
        d.line([(cx, ty0 + 2), (cx, ty1 - 2)], fill=BORDER, width=1)

    # Footer
    d.text(
        (48, 1134),
        "Strictly verified measurements on Colab G4 (BF16 vLLM) & local RX 7900 XTX (nefon-serve EXL3-v5 Super4 4.08bpw, MTP-3, KVarN k4v2).  |  4 Public EXL3-v5 Quants: Super4 4.08 / Mid3 3.05 / 2.05 / 1.80 bpw",
        fill=MUTED, font=f_foot,
    )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT_PNG, format="PNG", optimize=True)
    print(f"Saved {OUT_PNG} ({OUT_PNG.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
