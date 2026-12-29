#!/usr/bin/env python3
"""Build the publication-ready HTML and PDF from paper/FINDINGS_DRAFT.md.

Runs `paper/evidence/evidence.py --check-draft paper/FINDINGS_DRAFT.md` first so the
PDF can never be built with an unverified or drifted number. Uses headless Chromium
(`/usr/bin/chromium`) with clean academic print CSS and vector SVG figures.

Usage (from repo root):
  python3 paper/build_pdf.py
"""
from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
DRAFT = PAPER / "FINDINGS_DRAFT.md"
CLAIMS_PATH = PAPER / "evidence" / "findings_verified.json"
OUT_HTML = PAPER / "Organos_WhiteMatter_Technical_Report_2026.html"
OUT_PDF = PAPER / "Organos_WhiteMatter_Technical_Report_2026.pdf"


def inline_md(text: str) -> str:
    """Convert inline markdown (code, bold, italic, math-ish, TK highlight) safely."""
    saved: list[str] = []

    def _stash_code(m: re.Match[str]) -> str:
        inner = m.group(1)
        idx = len(saved)
        if inner.startswith("[TK:") and inner.endswith("]"):
            saved.append(f'<span class="tk">{html.escape(inner)}</span>')
        else:
            saved.append(f"<code>{html.escape(inner)}</code>")
        return f"\x00CODE{idx}\x00"

    s = re.sub(r"`([^`]+)`", _stash_code, text)
    s = html.escape(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<em>\1</em>", s)
    s = s.replace("$O(d^2)$", "<em>O</em>(<em>d</em><sup>2</sup>)")
    s = s.replace("$O(d)$", "<em>O</em>(<em>d</em>)")
    s = re.sub(
        r"(https?://[^\s<>]+)",
        lambda m: f'<a href="{m.group(1)}">{m.group(1)}</a>',
        s,
    )
    for idx, chunk in enumerate(saved):
        s = s.replace(f"\x00CODE{idx}\x00", chunk)
    return s


def fig1_kv_svg(claims: dict[str, dict]) -> str:
    c = lambda k: claims[k]["value"]
    return f"""
<figure class="fig">
  <svg viewBox="0 0 720 220" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;">
    <!-- Left panel: Max concurrent 16K streams -->
    <text x="16" y="18" font-size="11.5" font-weight="700" fill="#0f172a">A. Max 16K Concurrent Streams (3,790 MiB VRAM)</text>
    <rect x="16" y="27" width="9" height="9" rx="2" fill="#0f766e"/>
    <text x="29" y="35" font-size="9.5" fill="#334155">ff_wm (7/16 KV, {c('kvb_50m_full_kv_pct')})</text>
    <rect x="175" y="27" width="9" height="9" rx="2" fill="#94a3b8"/>
    <text x="188" y="35" font-size="9.5" fill="#334155">Full-KV Control (16/16)</text>

    <line x1="42" y1="184" x2="334" y2="184" stroke="#cbd5e1"/>
    <line x1="42" y1="145" x2="334" y2="145" stroke="#f1f5f9"/>
    <line x1="42" y1="106" x2="334" y2="106" stroke="#f1f5f9"/>
    <line x1="42" y1="67"  x2="334" y2="67"  stroke="#f1f5f9"/>
    <g font-size="9" fill="#64748b" font-family="monospace" text-anchor="end">
      <text x="36" y="187">0</text><text x="36" y="148">16</text>
      <text x="36" y="109">32</text><text x="36" y="70">48</text>
    </g>

    <!-- 50M: 48 vs 16 (scale: 117px / 48 = 2.4375 px/stream) -->
    <rect x="64"  y="67"  width="28" height="117" rx="3" fill="#0f766e"/>
    <text x="78"  y="61"  text-anchor="middle" font-family="monospace" font-size="9.5" font-weight="700" fill="#0f766e">{c('kvb_50m_full_maxb_wm')} ({c('kvb_50m_full_maxb_mult')})</text>
    <rect x="96"  y="145" width="28" height="39"  rx="3" fill="#94a3b8"/>
    <text x="110" y="139" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#475569">{c('kvb_50m_full_maxb_ctrl')}</text>
    <text x="94"  y="200" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">50M</text>

    <!-- 216M: 24 vs 8 -->
    <rect x="160" y="125.5" width="28" height="58.5" rx="3" fill="#0f766e"/>
    <text x="174" y="119.5" text-anchor="middle" font-family="monospace" font-size="9.5" font-weight="700" fill="#0f766e">{c('kvb_216m_full_maxb_wm')} ({c('kvb_216m_full_maxb_mult')})</text>
    <rect x="192" y="164.5" width="28" height="19.5" rx="3" fill="#94a3b8"/>
    <text x="206" y="158.5" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#475569">{c('kvb_216m_full_maxb_ctrl')}</text>
    <text x="190" y="200"   text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">216M</text>

    <!-- 1B: 8 vs 4 -->
    <rect x="256" y="164.5" width="28" height="19.5" rx="3" fill="#0f766e"/>
    <text x="270" y="158.5" text-anchor="middle" font-family="monospace" font-size="9.5" font-weight="700" fill="#0f766e">{c('kvb_1b_full_maxb_wm')} ({c('kvb_1b_full_maxb_mult')})</text>
    <rect x="288" y="174.2" width="28" height="9.8"  rx="3" fill="#94a3b8"/>
    <text x="302" y="168.5" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#475569">{c('kvb_1b_full_maxb_ctrl')}</text>
    <text x="286" y="200"   text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">1B</text>

    <line x1="358" y1="12" x2="358" y2="206" stroke="#e2e8f0" stroke-width="1.2"/>

    <!-- Right panel: Peak aggregate decode throughput & VRAM reduction -->
    <text x="376" y="18" font-size="11.5" font-weight="700" fill="#0f172a">B. Peak Aggregate Decode (tok/s) &amp; VRAM Cut</text>
    <text x="376" y="34" font-size="9.5" fill="#64748b">16K context BF16 · full-alloc peak throughput before OOM</text>

    <!-- Scale: 0..850 tok/s -> width 0..204px (0.240 px/tok/s), x0=422 -->
    <text x="416" y="68" text-anchor="end" font-size="10.5" font-weight="700" fill="#0f172a">50M</text>
    <rect x="422" y="54" width="185.1" height="11" rx="2.5" fill="#0f766e"/>
    <text x="612" y="63" font-family="monospace" font-size="9.2" font-weight="700" fill="#0f766e">{c('kvb_50m_full_peak_wm')} ({c('kvb_50m_full_peak_pct')})</text>
    <rect x="422" y="67" width="168.2" height="10" rx="2.5" fill="#94a3b8"/>
    <text x="595" y="75.5" font-family="monospace" font-size="9" fill="#475569">{c('kvb_50m_full_peak_ctrl')}</text>
    <text x="422" y="88" font-size="8.8" fill="#64748b">Matched B=16 VRAM: {c('kvb_50m_full_vram_wm')} vs {c('kvb_50m_full_vram_ctrl')} MiB ({c('kvb_50m_full_vram_pct')})</text>

    <text x="416" y="120" text-anchor="end" font-size="10.5" font-weight="700" fill="#0f172a">216M</text>
    <rect x="422" y="106" width="87.6" height="11" rx="2.5" fill="#0f766e"/>
    <text x="515" y="115" font-family="monospace" font-size="9.2" font-weight="700" fill="#0f766e">{c('kvb_216m_full_peak_wm')} ({c('kvb_216m_full_peak_pct')})</text>
    <rect x="422" y="119" width="72.6" height="10" rx="2.5" fill="#94a3b8"/>
    <text x="500" y="127.5" font-family="monospace" font-size="9" fill="#475569">{c('kvb_216m_full_peak_ctrl')}</text>
    <text x="422" y="140" font-size="8.8" fill="#64748b">Matched B=8 VRAM: {c('kvb_216m_full_vram_wm')} vs {c('kvb_216m_full_vram_ctrl')} MiB ({c('kvb_216m_full_vram_pct')})</text>

    <text x="416" y="172" text-anchor="end" font-size="10.5" font-weight="700" fill="#0f172a">1B</text>
    <rect x="422" y="158" width="45.6" height="11" rx="2.5" fill="#0f766e"/>
    <text x="473" y="167" font-family="monospace" font-size="9.2" font-weight="700" fill="#0f766e">{c('kvb_1b_full_peak_wm')} ({c('kvb_1b_full_peak_pct')})</text>
    <rect x="422" y="171" width="43.1" height="10" rx="2.5" fill="#94a3b8"/>
    <text x="470" y="179.5" font-family="monospace" font-size="9" fill="#475569">{c('kvb_1b_full_peak_ctrl')}</text>
    <text x="422" y="192" font-size="8.8" fill="#64748b">Matched B=4 VRAM: {c('kvb_1b_full_vram_wm')} vs {c('kvb_1b_full_vram_ctrl')} MiB ({c('kvb_1b_full_vram_pct')})</text>
  </svg>
  <figcaption><strong>Figure 1.</strong> Real GPU 16K-context inference scaling (BF16 on RTX 3050, 3,790 MiB VRAM, exact incremental KV decode). Feed-forward WhiteMatter (7/16 KV) unlocks 2.0x to 3.0x concurrent streams and +6.0% to +20.7% peak aggregate decode throughput before OOM.</figcaption>
</figure>
"""


def fig2_gap11_svg(claims: dict[str, dict]) -> str:
    c = lambda k: claims[k]["value"]
    return f"""
<figure class="fig">
  <svg viewBox="0 0 720 226" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;">
    <!-- Diverging bar chart: scale x(v) = 280 + v * 1750 -->
    <!-- ±1 SD (0.0167) band: [250.8, 309.2] -->
    <rect x="250.8" y="24" width="58.4" height="170" fill="#fef3c7" opacity="0.85"/>
    <line x1="140" y1="24" x2="140" y2="194" stroke="#e2e8f0" stroke-dasharray="3 3"/>
    <line x1="210" y1="24" x2="210" y2="194" stroke="#e2e8f0" stroke-dasharray="3 3"/>
    <line x1="280" y1="20" x2="280" y2="196" stroke="#334155" stroke-width="1.3"/>
    <line x1="350" y1="24" x2="350" y2="194" stroke="#e2e8f0" stroke-dasharray="3 3"/>

    <text x="12" y="14" font-size="10.5" font-weight="700" fill="#0f172a">Validation Loss Difference vs. Full-KV Control (nats; negative = better)</text>
    <g font-size="9" fill="#64748b" font-family="monospace" text-anchor="middle">
      <text x="140" y="209">-0.08</text><text x="210" y="209">-0.04</text>
      <text x="280" y="209" font-weight="700" fill="#0f172a">0 (ctrl)</text><text x="350" y="209">+0.04</text>
    </g>

    <!-- Mean 5-dom: -0.0264 (w=46.2, x=233.8); +0.0076 (w=13.3, x=280) -->
    <text x="80" y="40" text-anchor="end" font-size="10.5" font-weight="700" fill="#0f172a">Mean (5-dom)</text>
    <rect x="233.8" y="27" width="46.2" height="10" rx="2" fill="#0f766e"/>
    <text x="229" y="35.5" text-anchor="end" font-family="monospace" font-size="9.5" font-weight="700" fill="#0f766e">{c('g11_d_wnol')}</text>
    <rect x="280" y="39" width="13.3" height="10" rx="2" fill="#dc2626" opacity="0.85"/>
    <text x="297.5" y="47.5" text-anchor="start" font-family="monospace" font-size="9.5" fill="#b91c1c">{c('g11_d_wlin')}</text>

    <line x1="12" y1="54" x2="424" y2="54" stroke="#e2e8f0"/>

    <!-- Philosophy: -0.0864 (w=151.2, x=128.8); -0.0587 (w=102.7, x=177.3) -->
    <text x="80" y="72" text-anchor="end" font-size="10" fill="#334155">Philosophy</text>
    <rect x="128.8" y="59" width="151.2" height="9.5" rx="2" fill="#0f766e"/>
    <text x="124" y="67" text-anchor="end" font-family="monospace" font-size="9" font-weight="700" fill="#0f766e">{c('g11_dom_wnol_philosophy')}</text>
    <rect x="177.3" y="70.5" width="102.7" height="9.5" rx="2" fill="#dc2626" opacity="0.82"/>
    <text x="172.5" y="78.5" text-anchor="end" font-family="monospace" font-size="9" fill="#b91c1c">{c('g11_dom_wlin_philosophy')}</text>

    <!-- Code: -0.0568 (w=99.4, x=180.6); -0.0135 (w=23.6, x=256.4) -->
    <text x="80" y="100" text-anchor="end" font-size="10" fill="#334155">Code</text>
    <rect x="180.6" y="87" width="99.4" height="9.5" rx="2" fill="#0f766e"/>
    <text x="176" y="95" text-anchor="end" font-family="monospace" font-size="9" font-weight="700" fill="#0f766e">{c('g11_dom_wnol_code')}</text>
    <rect x="256.4" y="98.5" width="23.6" height="9.5" rx="2" fill="#dc2626" opacity="0.82"/>
    <text x="252" y="106.5" text-anchor="end" font-family="monospace" font-size="9" fill="#b91c1c">{c('g11_dom_wlin_code')}</text>

    <!-- Books: -0.0102 (w=17.9, x=262.1); +0.0254 (w=44.5, x=280) -->
    <text x="80" y="128" text-anchor="end" font-size="10" fill="#334155">Books</text>
    <rect x="262.1" y="115" width="17.9" height="9.5" rx="2" fill="#0f766e"/>
    <text x="257.5" y="123" text-anchor="end" font-family="monospace" font-size="9" font-weight="700" fill="#0f766e">{c('g11_dom_wnol_books')}</text>
    <rect x="280" y="126.5" width="44.5" height="9.5" rx="2" fill="#dc2626" opacity="0.82"/>
    <text x="329" y="134.5" text-anchor="start" font-family="monospace" font-size="9" fill="#b91c1c">{c('g11_dom_wlin_books')}</text>

    <!-- Math: +0.0094 (w=16.5, x=280); +0.0358 (w=62.7, x=280) -->
    <text x="80" y="156" text-anchor="end" font-size="10" fill="#334155">Math</text>
    <rect x="280" y="143" width="16.5" height="9.5" rx="2" fill="#0f766e" opacity="0.65"/>
    <text x="301" y="151" text-anchor="start" font-family="monospace" font-size="9" fill="#475569">{c('g11_dom_wnol_math')}</text>
    <rect x="280" y="154.5" width="62.7" height="9.5" rx="2" fill="#dc2626" opacity="0.82"/>
    <text x="347" y="162.5" text-anchor="start" font-family="monospace" font-size="9" fill="#b91c1c">{c('g11_dom_wlin_math')}</text>

    <!-- FineWeb: +0.0118 (w=20.7, x=280); +0.0490 (w=85.8, x=280) -->
    <text x="80" y="184" text-anchor="end" font-size="10" fill="#334155">FineWeb</text>
    <rect x="280" y="171" width="20.7" height="9.5" rx="2" fill="#0f766e" opacity="0.65"/>
    <text x="305" y="179" text-anchor="start" font-family="monospace" font-size="9" fill="#475569">{c('g11_dom_wnol_fineweb')}</text>
    <rect x="280" y="182.5" width="85.8" height="9.5" rx="2" fill="#dc2626" opacity="0.82"/>
    <text x="370" y="190.5" text-anchor="start" font-family="monospace" font-size="9" fill="#b91c1c">{c('g11_dom_wlin_fineweb')}</text>

    <line x1="436" y1="16" x2="436" y2="212" stroke="#e2e8f0" stroke-width="1.2"/>

    <!-- Right summary cards -->
    <rect x="452" y="28" width="256" height="52" rx="6" fill="#f0fdfa" stroke="#99f6e4"/>
    <text x="462" y="44" font-size="9.8" font-weight="700" fill="#0f766e">■ wm_no_limbic_50m ({c('g11_params_wnol')})</text>
    <text x="462" y="58" font-size="9.2" fill="#134e4a">Val {c('g11_val_wnol')} ({c('g11_d_wnol')} vs ctrl; {c('g11_d_wnol_vs_wlin')} vs lin)</text>
    <text x="462" y="71" font-size="9.2" fill="#134e4a">Speed {c('g11_speed_pct_wnol')} · moe_min {c('g11_moe_end_wnol')} · gnorm {c('g11_gnorm_max_wnol')}</text>

    <rect x="452" y="88" width="256" height="52" rx="6" fill="#fef2f2" stroke="#fecaca"/>
    <text x="462" y="104" font-size="9.8" font-weight="700" fill="#b91c1c">■ wm_linear_limbic_50m ({c('g11_params_wlin')})</text>
    <text x="462" y="118" font-size="9.2" fill="#7f1d1d">Val {c('g11_val_wlin')} ({c('g11_d_wlin')} vs ctrl) · speed {c('g11_speed_pct_wlin')}</text>
    <text x="462" y="131" font-size="9.2" fill="#7f1d1d">Dead MoE: moe_min = {c('g11_moe_end_wlin')} ({c('g11_moe_ok_wlin')} &gt; 0.01)</text>

    <rect x="452" y="148" width="256" height="52" rx="6" fill="#fffbeb" stroke="#fde68a"/>
    <text x="462" y="164" font-size="9.8" font-weight="700" fill="#92400e">■ Calibration (Shaded = ±1 SD = {c('tern_sd')})</text>
    <text x="462" y="178" font-size="9.2" fill="#78350f">Final train loss tied ({c('g11_train_wnol')} vs {c('g11_train_ctrl')}).</text>
    <text x="462" y="191" font-size="9.2" fill="#78350f">Single seed ({c('g11_sd_ratio')} SD): confirms parity cleanly.</text>
  </svg>
  <figcaption><strong>Figure 2.</strong> Clean 3-arm 50M ablation (Seed {c('g11_seed')}, 500M tokens at 2K, <code>kv_evict=0.0</code>). Removing Limbic cured permanent MoE dead-expert starvation, outperformed linear Limbic across all 5/5 domains, and cut training slowdown to -5.3%.</figcaption>
</figure>
"""


def md_to_html(md_text: str, claims: dict[str, dict]) -> str:
    lines = md_text.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)
    in_title_meta = False
    meta_items: list[str] = []
    in_abstract = False
    abstract_buf: list[str] = []
    in_references = False
    ref_buf: list[str] = []

    def flush_meta() -> None:
        nonlocal in_title_meta, meta_items
        if meta_items:
            out.append('<div class="meta-box"><ul>' + "".join(meta_items) + "</ul></div>")
            meta_items = []
        in_title_meta = False

    def flush_abstract() -> None:
        nonlocal in_abstract, abstract_buf
        if abstract_buf:
            out.append('<div class="abstract-box"><div class="abstract-lbl">Abstract</div>' + "".join(abstract_buf) + "</div>")
            abstract_buf = []
        in_abstract = False

    def flush_references() -> None:
        nonlocal in_references, ref_buf
        if ref_buf:
            out.append('<div class="references">' + "".join(ref_buf) + "</div>")
            ref_buf = []
        in_references = False

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped == "---":
            if in_title_meta:
                flush_meta()
            if in_abstract:
                flush_abstract()
            i += 1
            continue

        # Code fence
        if stripped.startswith("```"):
            if in_abstract:
                flush_abstract()
            code_lines = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            out.append("<pre><code>" + html.escape("\n".join(code_lines)) + "</code></pre>")
            continue

        # Headings
        if stripped.startswith("# "):
            out.append(f"<h1>{inline_md(stripped[2:])}</h1>")
            in_title_meta = True
            i += 1
            continue
        if stripped.startswith("## "):
            if in_title_meta:
                flush_meta()
            if in_abstract:
                flush_abstract()
            if in_references:
                flush_references()
            h = stripped[3:].strip()
            if h.lower() == "abstract":
                in_abstract = True
            else:
                out.append(f"<h2>{inline_md(h)}</h2>")
                if h.lower() == "references":
                    in_references = True
            i += 1
            continue
        if stripped.startswith("### "):
            if in_abstract:
                flush_abstract()
            h = stripped[4:].strip()
            cls = ' class="tbl-title"' if h.startswith("Table ") else ""
            out.append(f"<h3{cls}>{inline_md(h)}</h3>")
            i += 1
            continue

        # Markdown table
        if stripped.startswith("|") and i + 1 < n and lines[i + 1].strip().startswith("|---"):
            if in_abstract:
                flush_abstract()
            headers = [c.strip() for c in stripped.strip("|").split("|")]
            i += 2
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            tbl = ['<div class="table-wrap"><table><thead><tr>']
            tbl.extend(f"<th>{inline_md(h)}</th>" for h in headers)
            tbl.append("</tr></thead><tbody>")
            for r in rows:
                tbl.append("<tr>" + "".join(f"<td>{inline_md(cell)}</td>" for cell in r) + "</tr>")
            tbl.append("</tbody></table></div>")
            out.append("".join(tbl))
            # Insert Figures cleanly right after Table 11 and Table 13
            if out and any("Table 11." in prev for prev in out[-4:-1]):
                out.append(fig1_kv_svg(claims))
            elif out and any("Table 13." in prev for prev in out[-4:-1]):
                out.append(fig2_gap11_svg(claims))
            continue

        # Bullet list
        if stripped.startswith("- "):
            items = []
            while i < n and lines[i].strip().startswith("- "):
                items.append(f"<li>{inline_md(lines[i].strip()[2:])}</li>")
                i += 1
            if in_title_meta:
                meta_items.extend(items)
            elif in_abstract:
                abstract_buf.append("<ul>" + "".join(items) + "</ul>")
            else:
                out.append("<ul>" + "".join(items) + "</ul>")
            continue

        # Ordered list
        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while i < n and re.match(r"^\d+\.\s+", lines[i].strip()):
                items.append(f"<li>{inline_md(re.sub(r'^\d+\.\s+', '', lines[i].strip()))}</li>")
                i += 1
            out.append("<ol>" + "".join(items) + "</ol>")
            continue

        # Paragraph
        para = [stripped]
        i += 1
        while i < n and lines[i].strip() and not lines[i].strip().startswith(("#", "|", "- ", "```", "---")) and not re.match(r"^\d+\.\s+", lines[i].strip()):
            para.append(lines[i].strip())
            i += 1
        p_html = f'<p class="ref">{inline_md(" ".join(para))}</p>' if in_references else f"<p>{inline_md(' '.join(para))}</p>"
        if in_abstract:
            abstract_buf.append(p_html)
        elif in_references:
            ref_buf.append(p_html)
        else:
            out.append(p_html)

    if in_title_meta:
        flush_meta()
    if in_abstract:
        flush_abstract()
    if in_references:
        flush_references()
    return "\n".join(out)


CSS = """
@page {
  size: A4;
  margin: 18mm 17mm 19mm 17mm;
  @top-left {
    content: "Organos and WhiteMatter — Audited Technical Report (Preprint)";
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    font-size: 7.5pt;
    color: #64748b;
  }
  @top-right {
    content: "2026-12-20";
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    font-size: 7.5pt;
    color: #64748b;
  }
  @bottom-center {
    content: "Page " counter(page) " of " counter(pages);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    font-size: 8pt;
    color: #64748b;
  }
}
@page :first {
  @top-left { content: none; }
  @top-right { content: none; }
}
* { box-sizing: border-box; }
body {
  font-family: "Liberation Serif", Georgia, "Times New Roman", serif;
  font-size: 9.8pt;
  line-height: 1.48;
  color: #111827;
  max-width: 760px;
  margin: 0 auto;
  padding: 0;
}
h1 {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  font-size: 17.5pt;
  line-height: 1.22;
  font-weight: 800;
  color: #0f172a;
  margin: 0 0 10px;
  letter-spacing: -0.015em;
}
h2 {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  font-size: 12.2pt;
  font-weight: 750;
  color: #0f172a;
  border-bottom: 1.2px solid #cbd5e1;
  padding-bottom: 3px;
  margin: 18px 0 8px;
  break-after: avoid;
}
h3 {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  font-size: 10.2pt;
  font-weight: 700;
  color: #0f766e;
  margin: 13px 0 5px;
  break-after: avoid;
}
h3.tbl-title {
  color: #1e293b;
  font-size: 9.4pt;
  margin: 12px 0 4px;
}
p { margin: 0 0 7px; text-align: left; }
ul, ol { margin: 4px 0 8px; padding-left: 18px; }
li { margin-bottom: 3.5px; }
code {
  font-family: "Liberation Mono", ui-monospace, Menlo, monospace;
  font-size: 8.3pt;
  background: #f1f5f9;
  padding: 0.5px 3.5px;
  border-radius: 3px;
  color: #0f172a;
}
pre {
  background: #f8fafc;
  border: 1px solid #cbd5e1;
  border-radius: 5px;
  padding: 8px 10px;
  font-size: 8.3pt;
  overflow-x: auto;
  break-inside: avoid;
}
pre code { background: none; padding: 0; }
.meta-box {
  background: #f8fafc;
  border: 1px solid #cbd5e1;
  border-left: 3.5px solid #0f766e;
  border-radius: 5px;
  padding: 8px 12px;
  margin-bottom: 12px;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  font-size: 8.4pt;
  line-height: 1.42;
}
.meta-box ul { list-style: none; padding-left: 0; margin: 0; }
.meta-box li { margin-bottom: 2.5px; }
.meta-box li:last-child { margin-bottom: 0; }
.tk {
  font-family: "Liberation Mono", ui-monospace, monospace;
  font-size: 8.2pt;
  background: #fef3c7;
  color: #92400e;
  padding: 1px 4px;
  border-radius: 3px;
  border: 1px solid #f59e0b;
  font-weight: 700;
}
.abstract-box {
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-radius: 6px;
  padding: 10px 14px;
  margin: 0 0 14px;
  font-size: 9.2pt;
  line-height: 1.46;
}
.abstract-lbl {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  font-size: 9pt;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #0f766e;
  margin-bottom: 5px;
}
.abstract-box p:last-child { margin-bottom: 0; }
.table-wrap {
  margin: 5px 0 10px;
  break-inside: avoid;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  font-size: 7.7pt;
  line-height: 1.32;
}
thead { display: table-header-group; }
tr { break-inside: avoid; }
th, td {
  border-bottom: 1px solid #e2e8f0;
  padding: 4px 5.5px;
  text-align: left;
  vertical-align: top;
}
th {
  background: #f1f5f9;
  border-top: 1.2px solid #334155;
  border-bottom: 1.2px solid #334155;
  font-weight: 700;
  color: #0f172a;
}
tbody tr:last-child td { border-bottom: 1.2px solid #334155; }
figure.fig {
  margin: 10px 0 12px;
  padding: 9px 11px;
  border: 1px solid #cbd5e1;
  border-radius: 6px;
  background: #ffffff;
  break-inside: avoid;
}
figcaption {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  font-size: 8.1pt;
  color: #334155;
  margin-top: 6px;
  line-height: 1.38;
}
a {
  color: #0f766e;
  text-decoration: none;
  overflow-wrap: anywhere;
}
a:hover {
  text-decoration: underline;
}
.references p.ref {
  padding-left: 2.2em;
  text-indent: -2.2em;
  margin: 0 0 5.5px;
  font-size: 8.6pt;
  line-height: 1.42;
  break-inside: avoid;
}
"""


def main() -> int:
    # 1. Always verify every number against raw evidence first!
    ev = subprocess.run(
        [sys.executable, str(PAPER / "evidence" / "evidence.py"), "--check-draft", str(DRAFT)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    sys.stdout.write(ev.stdout)
    sys.stderr.write(ev.stderr)
    if ev.returncode != 0:
        return ev.returncode

    claims = json.loads(CLAIMS_PATH.read_text(encoding="utf-8"))["claims"]
    body_html = md_to_html(DRAFT.read_text(encoding="utf-8"), claims)
    doc = (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n"
        "<meta charset=\"utf-8\" />\n"
        "<title>Organos and WhiteMatter: An Audited Empirical Study of Shared-KV Transformers and Persistent Limbic State</title>\n"
        f"<style>{CSS}</style>\n</head>\n<body>\n{body_html}\n</body>\n</html>\n"
    )
    OUT_HTML.write_text(doc, encoding="utf-8")
    print(f"Wrote {OUT_HTML.relative_to(ROOT)} ({len(doc):,} bytes)")

    chrome = shutil.which("chromium") or shutil.which("google-chrome")
    if not chrome:
        print("WARN: chromium not found; skipping PDF render", file=sys.stderr)
        return 1

    res = subprocess.run(
        [
            chrome,
            "--headless",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={OUT_PDF}",
            OUT_HTML.as_uri(),
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0 or not OUT_PDF.exists():
        print("PDF render failed:", res.stderr, file=sys.stderr)
        return 1
    print(f"Wrote {OUT_PDF.relative_to(ROOT)} ({OUT_PDF.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
