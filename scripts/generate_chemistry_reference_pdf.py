#!/usr/bin/env python3
"""
Generate a clean B2B partner & client PDF reference sheet in Russian:
  docs/Tungar-Chemistry-Reference-RU.pdf

Uses headless Chromium via Playwright for crisp vector typography, Cyrillic rendering,
custom SVG thermal-stability bar chart, and exact A4 pagination.
"""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path("/home/konstantin/work/battery-sim")
CATALOG_PATH = ROOT / "examples/contracts/batteries/catalog.json"
OUT_PDF = ROOT / "docs/Tungar-Chemistry-Reference-RU.pdf"
PREVIEW_DIR = Path("/home/konstantin/.gemini/antigravity/brain/4e764bf7-a635-4131-80b7-59fbd2fff74c/scratch/pdf_preview")

CHEMISTRIES = [
    {
        "code": "LFP",
        "name": "Литий-железо-фосфат",
        "formula": "LiFePO₄ / графит",
        "apps": "СНЭ (BESS), электробусы, EV standard-range, электроинструмент",
        "unom": "3.30 В",
        "t2": "237 °C",
        "tmax": "360–400 °C",
        "behavior": "Мягкий разгон без выделения решёточного O₂; при 0–33% SOC разгона нет",
        "level": "Прямая калибровка",
        "level_cls": "badge-cal",
        "basis": "Borealis 1-RC + Пельтье; UCCS A123 R(T) −25…+45 °C; Sheffield (23 ARC + 12 Oven) и KIT 18650/4680 holdout",
        "t2_val": 237,
        "bar_color": "#10b981",
    },
    {
        "code": "LTO",
        "name": "Литий-титанат",
        "formula": "NMC / Li₄Ti₅O₁₂",
        "apps": "Сверхбыстрая зарядка 5–10C, мороз до −30 °C, транспорт (Toshiba SCiB)",
        "unom": "2.27 В",
        "t2": "222 °C",
        "tmax": "388 °C",
        "behavior": "Очень мягкий пик (~69 °C/мин), нет распада графитового SEI; при 0% SOC не горит",
        "level": "1-RC калибровка + семейство TR",
        "level_cls": "badge-mix",
        "basis": "Hannover Toshiba SCiB-23Ah-01/02 до 100 А (слепой holdout 16.3 мВ / 0.7%); RWTH TR DB (записи LTO)",
        "t2_val": 222,
        "bar_color": "#06b6d4",
    },
    {
        "code": "Na-ion",
        "name": "Натрий-ионная (SIB)",
        "formula": "NFM / hard carbon",
        "apps": "Новое поколение СНЭ, городской электротранспорт, морозостойкие АКБ",
        "unom": "3.03 В",
        "t2": "222 °C",
        "tmax": "385–395 °C",
        "behavior": "Высокая термостойкость уровня LFP; при 0% SOC разгона нет",
        "level": "Прямая калибровка",
        "level_cls": "badge-cal",
        "basis": "Mendeley 3.2 Ah −5…+45 °C (слепой holdout bat2 12.5%); KIT SIB 18650 ES-ARC (holdout +3.0/−4.3 °C)",
        "t2_val": 222,
        "bar_color": "#0ea5e9",
    },
    {
        "code": "NMC111",
        "name": "Никель-марганец-кобальт 1:1:1",
        "formula": "LiNi₀.₃₃Mn₀.₃₃Co₀.₃₃O₂ / графит",
        "apps": "Промышленные модули и классические EV-ячейки (самая стабильная NMC)",
        "unom": "3.65 В",
        "t2": "207 °C",
        "tmax": "665 °C",
        "behavior": "Наиболее поздний порог среди NMC; умеренная потеря массы (~37%)",
        "level": "Закон семейства",
        "level_cls": "badge-fam",
        "basis": "RWTH Global TR DB (n=77 TR / 39 ARC, 50/50 holdout) + калориметрия NREL FTRC v2",
        "t2_val": 207,
        "bar_color": "#3b82f6",
    },
    {
        "code": "NMC532",
        "name": "Никель-марганец-кобальт 5:3:2",
        "formula": "LiNi₀.₅Mn₀.₃Co₀.₂O₂ / графит",
        "apps": "Средне-никелевые EV и промбатареи (баланс ресурса и энергоёмкости)",
        "unom": "3.65 В",
        "t2": "197 °C",
        "tmax": "676 °C",
        "behavior": "Сбалансированный каскад между NMC111 и NMC622; при 0% SOC субкритична",
        "level": "Закон семейства",
        "level_cls": "badge-fam",
        "basis": "RWTH Global TR DB (n=132 TR / 45 ARC, holdout T_max 676 vs 679 °C) + NREL FTRC v2",
        "t2_val": 197,
        "bar_color": "#6366f1",
    },
    {
        "code": "LCO",
        "name": "Литий-кобальт-оксид",
        "formula": "LiCoO₂ / графит",
        "apps": "Электроника, БПЛА и RC LiPo-паучи (Kokam, Turnigy), компактные сборки",
        "unom": "3.70 В",
        "t2": "195 °C",
        "tmax": "666 °C",
        "behavior": "Позднее начало саморазогрева T1 (~116 °C), меньшая потеря массы (~28%)",
        "level": "Закон семейства + паучи 3D CUDA",
        "level_cls": "badge-mix",
        "basis": "RWTH TR DB (n=108 TR / 22 ARC, holdout 195 vs 188 °C) + NREL Sanyo-A; Oxford/Mendeley 3D CUDA (0.21–0.24 K)",
        "t2_val": 195,
        "bar_color": "#8b5cf6",
    },
    {
        "code": "NMC622",
        "name": "Никель-марганец-кобальт 6:2:2",
        "formula": "LiNi₀.₆Mn₀.₂Co₀.₂O₂ / графит",
        "apps": "Массовые EV-призмы (PHEV2 / BEV) и силовые паучи",
        "unom": "3.65 В",
        "t2": "188 °C",
        "tmax": "670 °C",
        "behavior": "Быстрый разгон и высокое газовыделение (~2.0 л/А·ч)",
        "level": "Закон семейства",
        "level_cls": "badge-fam",
        "basis": "RWTH TR DB (n=74 TR / 19 ARC, holdout 188 vs 192 °C) + кросс-проверка KIT 4680 NMC + Elsner STA",
        "t2_val": 188,
        "bar_color": "#f59e0b",
    },
    {
        "code": "NCA",
        "name": "Никель-кобальт-алюминий",
        "formula": "LiNi₀.₈Co₀.₁₅Al₀.₀₅O₂ / графит (Si-C)",
        "apps": "Цилиндрические ячейки Tesla-класса (18650/21700), высокотоковые сборки",
        "unom": "3.65 В",
        "t2": "182 °C",
        "tmax": "680–715 °C",
        "behavior": "Высокое удельное энерговыделение (~1270 кДж/кг), быстрый выброс",
        "level": "Высокая калибровка",
        "level_cls": "badge-cal",
        "basis": "3D CUDA электрика −20…+45 °C (NCR18650PF 0.23 K, 30T 0.31 K); сырые KIT 21700 NCA_HP/HE (0–100% SOC) + NREL + Kwak",
        "t2_val": 182,
        "bar_color": "#f97316",
    },
    {
        "code": "NMC811",
        "name": "Высоконикелевый NMC 8:1:1",
        "formula": "LiNi₀.₈Mn₀.₁Co₀.₁O₂ / SiOₓ-C",
        "apps": "Дальнобойные EV, авиация/БПЛА, высокоэнергетические 21700 и EV-паучи",
        "unom": "3.73 В",
        "t2": "175 °C",
        "tmax": "690–730 °C",
        "behavior": "Наиболее ранний порог разгона и максимальное энерговыделение (~1350 кДж/кг)",
        "level": "Высокая калибровка",
        "level_cls": "badge-cal",
        "basis": "LG HG2 (жизненный цикл + HWS-ARC + NREL FTRC + 3D CUDA 0.30 K); сырые KIT 18650 & 21700 ARC (0–100% SOC)",
        "t2_val": 175,
        "bar_color": "#ef4444",
    },
]

FMT_RU = {
    "cylinder": "Цилиндр",
    "prismatic": "Призма",
    "pouch": "Пауч (LiPo)",
}


def build_stability_svg() -> str:
    # Horizontal stability scale from NMC811 (175 C) to LFP (237 C)
    w, h = 710, 198
    pad_l, pad_r = 76, 132
    bar_w = w - pad_l - pad_r
    min_t, max_t = 150.0, 245.0
    rows_svg = []
    # Grid ticks
    for tick in (160, 180, 200, 220, 240):
        x = pad_l + (tick - min_t) / (max_t - min_t) * bar_w
        rows_svg.append(
            f'<line x1="{x:.1f}" y1="18" x2="{x:.1f}" y2="{h-22}" stroke="#e2e8f0" stroke-dasharray="3 3" stroke-width="1"/>'
            f'<text x="{x:.1f}" y="{h-7}" text-anchor="middle" fill="#64748b" font-size="9" font-family="DejaVu Sans, sans-serif">{tick} °C</text>'
        )
    ordered = sorted(CHEMISTRIES, key=lambda c: c["t2_val"], reverse=True)
    y0 = 24
    step = 16.5
    for idx, ch in enumerate(ordered):
        y = y0 + idx * step
        bw = (ch["t2_val"] - min_t) / (max_t - min_t) * bar_w
        rows_svg.append(
            f'<text x="{pad_l - 8}" y="{y + 9:.1f}" text-anchor="end" fill="#0f172a" font-size="9.5" font-weight="700" font-family="DejaVu Sans, sans-serif">{ch["code"]}</text>'
            f'<rect x="{pad_l}" y="{y:.1f}" width="{bw:.1f}" height="11.5" rx="3" fill="{ch["bar_color"]}" opacity="0.88"/>'
            f'<text x="{pad_l + bw + 6:.1f}" y="{y + 9:.1f}" fill="#334155" font-size="8.8" font-weight="600" font-family="DejaVu Sans, sans-serif">{ch["t2_val"]} °C  (пик {ch["tmax"]})</text>'
        )
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg">'
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>'
        f'<text x="{pad_l}" y="13" fill="#475569" font-size="8.5" font-weight="600" font-family="DejaVu Sans, sans-serif">Порог лавинообразного разгона T₂ (100% SOC, 10–60 °C/мин) — чем правее, тем выше термостойкость</text>'
        + "".join(rows_svg)
        + "</svg>"
    )


def build_html(catalog: dict) -> str:
    chem_rows = []
    for c in CHEMISTRIES:
        chem_rows.append(f"""
        <tr>
          <td>
            <div class="chem-code">{c['code']}</div>
            <div class="chem-sub">{c['name']}</div>
            <div class="chem-formula">{c['formula']}</div>
          </td>
          <td>{c['apps']}</td>
          <td class="num">{c['unom']}</td>
          <td class="num"><strong>{c['t2']}</strong><br/><span class="muted">{c['tmax']}</span></td>
          <td>
            <div class="beh">{c['behavior']}</div>
          </td>
          <td>
            <span class="badge {c['level_cls']}">{c['level']}</span>
            <div class="basis">{c['basis']}</div>
          </td>
        </tr>
        """)

    cat_rows = []
    for m in catalog["models"]:
        is_cal = str(m.get("qualification_summary", "")).lower().startswith("calibrated")
        fmt_key = m.get("geometry_kind", "cylinder")
        fmt_ru = FMT_RU.get(fmt_key, fmt_key)
        badge_cls = "badge-cal" if is_cal else "badge-fam"
        status_ru = "Прямая калибровка" if is_cal else "Кандидат / семейство"
        dims = m.get("dimensions_m", [])
        if fmt_key == "cylinder" and len(dims) >= 2:
            dim_s = f"Ø{dims[0]*2000:.1f} × {dims[1]*1000:.1f} мм"
        elif len(dims) >= 3:
            dim_s = f"{dims[0]*1000:.1f} × {dims[1]*1000:.1f} × {dims[2]*1000:.1f} мм"
        else:
            dim_s = "—"
        cat_rows.append(f"""
        <tr>
          <td><strong>{m['label']}</strong><div class="mono-id">{m['id']}</div></td>
          <td><span class="pill-chem">{m['chemistry_family']}</span></td>
          <td>{fmt_ru}<div class="muted">{dim_s}</div></td>
          <td class="num">{m['nominal_capacity_ah']:.2f} А·ч</td>
          <td class="num">{m['nominal_voltage_v']:.2f} В</td>
          <td><span class="badge {badge_cls}">{status_ru}</span></td>
        </tr>
        """)

    svg_chart = build_stability_svg()

    return f"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8" />
<title>Tungar — Справочник калиброванных химий и каталога ячеек</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 14mm 13mm 15mm 13mm;
    @bottom-left {{
      content: "Tungar Simulation Platform · Справочник химий и моделей ячеек";
      font-family: "DejaVu Sans", Arial, sans-serif;
      font-size: 7.5pt;
      color: #64748b;
    }}
    @bottom-right {{
      content: "Стр. " counter(page) " из " counter(pages);
      font-family: "DejaVu Sans", Arial, sans-serif;
      font-size: 7.5pt;
      color: #64748b;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "DejaVu Sans", "Liberation Sans", Arial, sans-serif;
    color: #0f172a;
    font-size: 8.5pt;
    line-height: 1.38;
    margin: 0;
  }}
  .hero {{
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 65%, #334155 100%);
    color: #f8fafc;
    border-radius: 10px;
    padding: 16px 20px;
    margin-bottom: 12px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
  }}
  .hero-brand {{
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 6px;
  }}
  .hero-logo {{
    width: 26px;
    height: 26px;
    border-radius: 7px;
    background: linear-gradient(135deg, #f97316, #e11d48);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 13pt;
    color: #fff;
  }}
  .hero h1 {{
    margin: 0;
    font-size: 15.5pt;
    font-weight: 700;
    letter-spacing: -0.01em;
  }}
  .hero p {{
    margin: 4px 0 0 0;
    font-size: 8.8pt;
    color: #cbd5e1;
  }}
  .hero-stats {{
    display: flex;
    gap: 8px;
    flex-shrink: 0;
  }}
  .stat-box {{
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.16);
    border-radius: 8px;
    padding: 7px 11px;
    text-align: center;
    min-width: 72px;
  }}
  .stat-num {{
    font-size: 14pt;
    font-weight: 800;
    color: #38bdf8;
    line-height: 1.1;
  }}
  .stat-lbl {{
    font-size: 7pt;
    color: #cbd5e1;
    margin-top: 2px;
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }}
  h2 {{
    font-size: 11pt;
    font-weight: 700;
    color: #0f172a;
    margin: 12px 0 6px 0;
    padding-bottom: 3px;
    border-bottom: 2px solid #0ea5e9;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }}
  h2 span.sec-sub {{
    font-size: 7.8pt;
    font-weight: 400;
    color: #64748b;
  }}
  .intro-grid {{
    display: grid;
    grid-template-columns: 1.15fr 1fr;
    gap: 10px;
    margin-bottom: 10px;
  }}
  .card {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 9px 11px;
  }}
  .card h3 {{
    margin: 0 0 5px 0;
    font-size: 9pt;
    color: #0369a1;
  }}
  .card ul {{
    margin: 0;
    padding-left: 15px;
  }}
  .card li {{
    margin-bottom: 3px;
    font-size: 8pt;
    color: #334155;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.7pt;
    margin-top: 4px;
  }}
  th {{
    background: #0f172a;
    color: #f8fafc;
    font-weight: 600;
    text-align: left;
    padding: 5.5px 6px;
    font-size: 7.4pt;
  }}
  th.num, td.num {{
    text-align: right;
    white-space: nowrap;
  }}
  td {{
    padding: 4.2px 5.5px;
    border-bottom: 1px solid #e2e8f0;
    vertical-align: top;
  }}
  tr:nth-child(even) td {{
    background: #f8fafc;
  }}
  .chem-code {{
    font-weight: 800;
    font-size: 9pt;
    color: #0f172a;
  }}
  .chem-sub {{
    font-size: 7.3pt;
    color: #334155;
  }}
  .chem-formula {{
    font-size: 6.8pt;
    color: #64748b;
    font-family: "DejaVu Sans Mono", monospace;
    margin-top: 1px;
  }}
  .muted {{
    color: #64748b;
    font-size: 7pt;
  }}
  .mono-id {{
    font-family: "DejaVu Sans Mono", monospace;
    font-size: 6.7pt;
    color: #64748b;
  }}
  .badge {{
    display: inline-block;
    padding: 1.5px 5px;
    border-radius: 4px;
    font-size: 6.8pt;
    font-weight: 700;
    margin-bottom: 2px;
  }}
  .badge-cal {{
    background: #d1fae5;
    color: #065f46;
    border: 1px solid #6ee7b7;
  }}
  .badge-mix {{
    background: #e0f2fe;
    color: #075985;
    border: 1px solid #7dd3fc;
  }}
  .badge-fam {{
    background: #fef3c7;
    color: #92400e;
    border: 1px solid #fcd34d;
  }}
  .pill-chem {{
    display: inline-block;
    padding: 1.5px 5px;
    border-radius: 4px;
    background: #eff6ff;
    border: 1px solid #bfdbfe;
    color: #1d4ed8;
    font-weight: 600;
    font-size: 7pt;
  }}
  .basis {{
    font-size: 6.9pt;
    color: #475569;
    line-height: 1.3;
  }}
  .beh {{
    font-size: 7.4pt;
    color: #1e293b;
  }}
  .chart-wrap {{
    margin: 8px 0 6px 0;
  }}
  .page-break {{
    page-break-before: always;
  }}
  .note-box {{
    background: #fffbeb;
    border: 1px solid #fde68a;
    border-left: 4px solid #f59e0b;
    border-radius: 6px;
    padding: 8px 11px;
    margin-top: 10px;
    font-size: 7.8pt;
    color: #78350f;
  }}
  .note-box strong {{
    color: #451a03;
  }}
  table.cat-table td {{
    padding: 2.6px 5px;
    font-size: 7.3pt;
    line-height: 1.25;
  }}
  table.cat-table th {{
    padding: 4.5px 5px;
  }}
  .sources {{
    break-inside: avoid;
  }}
    margin-top: 10px;
    font-size: 7.1pt;
    color: #475569;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 8px 11px;
  }}
  .sources h4 {{
    margin: 0 0 4px 0;
    font-size: 8pt;
    color: #0f172a;
  }}
  .sources ul {{
    margin: 0;
    padding-left: 14px;
    columns: 2;
    column-gap: 18px;
  }}
  .sources li {{
    margin-bottom: 2.5px;
    break-inside: avoid;
  }}
</style>
</head>
<body>

  <div class="hero">
    <div>
      <div class="hero-brand">
        <span class="hero-logo">T</span>
        <span style="font-size: 9pt; font-weight: 700; color: #38bdf8; letter-spacing: 0.08em; text-transform: uppercase;">Tungar Simulation Platform</span>
      </div>
      <h1>Справочник калиброванных химий и ячеек</h1>
      <p>Инженерная справка для партнёров и клиентов · 3D тепловой разгон, электротермика 1-RC и конструктор ячеек по даташиту · Декабрь 2026</p>
    </div>
    <div class="hero-stats">
      <div class="stat-box">
        <div class="stat-num">9</div>
        <div class="stat-lbl">Семейств химии</div>
      </div>
      <div class="stat-box">
        <div class="stat-num">{len(catalog['models'])}</div>
        <div class="stat-lbl">Готовых ячеек</div>
      </div>
      <div class="stat-box">
        <div class="stat-num">3</div>
        <div class="stat-lbl">Форм-фактора</div>
      </div>
    </div>
  </div>

  <div class="intro-grid">
    <div class="card">
      <h3>Как работает моделирование ячейки клиента по даташиту</h3>
      <ul>
        <li><strong>Шаг 1. Выбор калиброванной химии:</strong> подгружаются интенсивные законы теплового разгона <code>R1/R2</code>, газовыделения и электротермики <code>1-RC + R(T) + R(SOC)</code>.</li>
        <li><strong>Шаг 2. Форма и габариты:</strong> цилиндр (18650 / 21700 / 4680 / любой Ø×H), призма или пауч (LiPo) с автоматическим пересчётом объёма, пор и теплоёмкости.</li>
        <li><strong>Шаг 3. Паспортные данные (даташит):</strong> ёмкость <code>А·ч</code>, номинальное напряжение <code>В</code>, масса ячейки <code>г</code>, внутреннее сопротивление <code>DCIR</code> или <code>ACIR 1 кГц</code>, корпус и клапан/шов.</li>
      </ul>
    </div>
    <div class="card">
      <h3>Что рассчитывается автоматически и где граница точности</h3>
      <ul>
        <li><strong>Точно масштабируется по даташиту:</strong> теплоёмкость <code>C</code>, запас электрической энергии <code>E = Q·U</code>, джоулев нагрев, пороги и энергетика разгона семейства, вскрытие клапана/шва и 3D-каскад в модуле.</li>
        <li><strong>Типовые для семейства (до замеров клиента):</strong> индивидуальная кривая <code>OCV(SOC)</code>, коэффициент Пельтье <code>dU/dT</code> и нестандартные присадки электролита / керамического сепаратора.</li>
        <li><strong>Индивидуальная сертификация:</strong> при наличии CSV-логов циклов или ARC-испытаний клиента модель докалибруется под конкретную ячейку.</li>
      </ul>
    </div>
  </div>

  <h2>1. Шкала термической стабильности доступных химий <span class="sec-sub">Полный заряд 100% SOC, адиабатический HWS-ARC</span></h2>
  <div class="chart-wrap">
    {svg_chart}
  </div>

  <div class="note-box">
    <strong>Прозрачность статусов квалификации:</strong> статус <em>«Прямая калибровка»</em> присваивается только моделям, у которых и электротермика, и кинетика разгона <code>R1/R2</code> откалиброваны на сырых экспериментальных кривых с проверкой на независимой ячейке (holdout) и верифицированы на 3D CUDA. Статус <em>«Закон семейства / Кандидат»</em> означает масштабируемый перенос калиброванного закона химии из открытых баз калориметрии и ARC-испытаний — достаточный для инженерного проектирования и сравнения сценариев, но требующий замеров конкретной ячейки для сертификационных расчётов.
  </div>

  <div class="page-break"></div>

  <h2>2. Поддерживаемые семейства химии (конструктор «From Chemistry») <span class="sec-sub">9 семейств · все основные коммерческие АКБ</span></h2>
  <table>
    <thead>
      <tr>
        <th style="width: 17%;">Химия и состав</th>
        <th style="width: 19%;">Типовое применение</th>
        <th class="num" style="width: 7%;">U<sub>nom</sub></th>
        <th class="num" style="width: 11%;">Порог T₂<br/>/ пик T<sub>max</sub></th>
        <th style="width: 21%;">Характер теплового разгона</th>
        <th style="width: 25%;">Уровень и экспериментальная база</th>
      </tr>
    </thead>
    <tbody>
      {''.join(chem_rows)}
    </tbody>
  </table>

  <div class="page-break"></div>

  <h2>3. Готовые пресеты ячеек в каталоге («Ready-Made Cell») <span class="sec-sub">{len(catalog['models'])} верифицированных моделей на 3D CUDA</span></h2>
  <p style="margin: 0 0 6px 0; font-size: 8pt; color: #334155;">
    Все пресеты проверены на строгий баланс массы, тепла, химии и кислорода на реальном 3D CUDA-решателе, а также на положительную инертную теплоёмкость и свободный поровый объём. Любой пресет можно использовать в сборке модуля сразу или взять как основу для кастомной ячейки по даташиту.
  </p>
  <table class="cat-table">
    <thead>
      <tr>
        <th style="width: 34%;">Модель в каталоге</th>
        <th style="width: 17%;">Химия</th>
        <th style="width: 19%;">Форм-фактор и габариты</th>
        <th class="num" style="width: 10%;">Ёмкость</th>
        <th class="num" style="width: 8%;">U<sub>nom</sub></th>
        <th style="width: 12%;">Статус</th>
      </tr>
    </thead>
    <tbody>
      {''.join(cat_rows)}
    </tbody>
  </table>

  <div class="sources" style="margin-top: 8px; padding: 6px 9px; font-size: 6.7pt;">
    <h4 style="margin-bottom: 3px; font-size: 7.5pt;">Открытые экспериментальные источники и научные базы, на которых построены модели</h4>
    <ul>
      <li><strong>KIT Ohneseit et al. (2023, 2025)</strong> — ES-ARC / HWS-ARC 18650, 21700, 4680: LFP, NMC, NCA, Na-ion (DOI: 10.5281/zenodo.7707929, 7867730, 14956641, 14956635).</li>
      <li><strong>Sheffield Bugryniec &amp; Brown (2025)</strong> — 23 ARC (0–120% SOC) и 12 Oven-тестов LFP 18650 (DOI: 10.15131/shef.data.29604494).</li>
      <li><strong>RWTH Global TR Database (2026)</strong> — сводная база испытаний теплового разгона LFP, NMC111/532/622/811, NCA, LCO, LTO (DOI: 10.5281/zenodo.18232447).</li>
      <li><strong>NREL Battery Failure Databank v2</strong> — фракционная калориметрия FTRC (разделение тепла корпуса и выбросов) по коммерческим 18650/21700.</li>
      <li><strong>UCCS Plett &amp; Trimboli / Borealis</strong> — температурная электротермика A123 ANR26650M1-B LFP (−25…+45 °C, DOI: 10.17632/p8kf893yv3.1).</li>
      <li><strong>Mendeley Na-ion 3.2 Ah (v1)</strong> — 10 Гц импульсные и ездовые циклы натрий-ионных ячеек −5…+45 °C (DOI: 10.17632/8m52sfrmpz.1).</li>
      <li><strong>Leibniz Univ. Hannover (Wiegelmann 2024)</strong> — двухъячеечная характеризация Toshiba SCiB 23 Ah LTO до 100 А (DOI: 10.5281/zenodo.14214783).</li>
      <li><strong>Oxford Degradation / Mendeley McMaster / Elsner (2025)</strong> — электротермика Kokam, Turnigy, Samsung 30T, Panasonic PF, LG HG2, STA NMC622.</li>
    </ul>
  </div>

</body>
</html>
"""


def main():
    catalog = json.loads(CATALOG_PATH.read_text())
    html = build_html(catalog)
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    html_path = PREVIEW_DIR / "reference.html"
    html_path.write_text(html, encoding="utf-8")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1100, "height": 1556})
        page.goto(html_path.as_uri(), wait_until="networkidle")
        page.pdf(
            path=str(OUT_PDF),
            format="A4",
            print_background=True,
            prefer_css_page_size=True,
        )
        browser.close()
    print(f"Generated PDF -> {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
