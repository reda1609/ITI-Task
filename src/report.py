"""Build the offline HTML report. Run after the audit:  python -m src.report"""
import base64
from pathlib import Path

import pandas as pd

OUT = Path("outputs")

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NIR calibration transfer report</title>
<style>
:root{color-scheme:light;--bg:#fff;--ink:#17222b;--line:#cbd5dc;--accent:#0b6170;--note:#eef5f6}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#111a21;--ink:#e3ebf0;--line:#344551;--accent:#6cc4d0;--note:#192a31}}
body{background:var(--bg);color:var(--ink);font:16px/1.6 system-ui,sans-serif;max-width:60rem;margin:auto;padding:1.5rem}
h1,h2{line-height:1.25;color:var(--accent)} h2{margin-top:2.5rem;border-bottom:1px solid var(--line)}
.status{background:var(--note);border-left:4px solid var(--accent);padding:.8rem 1rem}
.wrap{overflow-x:auto} table{border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid var(--line);padding:.3rem .8rem;text-align:right}
img{max-width:100%;background:#fff}
</style></head><body>
<h1>NIR calibration transfer across scanners</h1>
<div class="status"><strong>Recommendation: not yet available.</strong>
Only the data audit is complete. No model has been fitted, so nothing here supports a deployment decision.</div>

<h2>Data</h2>
<p>30 samples, 7 scanners, 3 scans each, 257 channels: 630 scans. 504 scans have reference values and
126 are set aside. Samples 2, 4, 13, 18, 21 and 27 are reserved for blind prediction.</p>

<h2>Completeness</h2>__join__
<h2>Reflectance values</h2>
<p>Values above 100% are kept, because reflectance is relative to a reference standard.</p>__values__
<h2>Largest disagreements between repeats</h2>
<p>Root mean square distance of the worst repeat from the mean of three, in reflectance points.
These cases are recorded for review, not removed.</p>__repeats__
<h2>Source scanners compared with scanner 3</h2>
<p>Differences between sample-averaged spectra, in reflectance points.</p>__scanners__
<h2>Repeatability and scanner differences</h2>__fig_repeats__
<h2>All source spectra</h2><p>The dashed line marks 100%.</p>__fig_all__

<h2>Processing decisions</h2>
<ul>
<li>Channels are matched by position; wavenumber grids must agree within 0.1 cm⁻¹.</li>
<li>Columns with blank names (from trailing commas) are dropped.</li>
<li>No scans are excluded.</li>
</ul>
<h2>Still to come</h2>
<p>Split design, validation metrics, prediction plot with sample IDs on hover, residuals by scanner,
paired transfer comparison and the deployment recommendation.</p>
</body></html>
"""


def table(name, rows=None):
    df = pd.read_csv(OUT / f"audit_{name}.csv")
    if rows:
        df = df.head(rows)
    return f'<div class="wrap">{df.to_html(index=False, border=0)}</div>'


def figure(name, alt):
    data = base64.b64encode((OUT / name).read_bytes()).decode()
    return f'<img alt="{alt}" src="data:image/png;base64,{data}">'


def main():
    parts = {
        "__join__": table("join"),
        "__values__": table("values"),
        "__repeats__": table("repeats", rows=8),
        "__scanners__": table("scanners"),
        "__fig_repeats__": figure("repeats.png", "Repeats of sample 1 within and across scanners"),
        "__fig_all__": figure("all_spectra.png", "All spectra from the five source scanners"),
    }
    html = PAGE
    for key, value in parts.items():
        html = html.replace(key, value)
    Path("report.html").write_text(html, encoding="utf-8")
    print("Wrote report.html")


if __name__ == "__main__":
    main()
