"""Build the offline HTML report. Run after audit, calibrate, transfer, evaluate, train and predict:  python -m src.report"""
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
<div class="status"><strong>Recommendation: do not deploy to scanner 74 yet. Measure more reference samples on it first.</strong>
On scanner 41, both targets pass the deployment rules with bias correction. The gain for TLC/SUM is small and
uncertain, and there is none for Starch/SUM.<br><strong>Main limitation:</strong> 24 samples and one rehearsal scanner;
nothing validates performance on scanner 74. Some Starch/SUM predictions are negative, which is physically impossible.</div>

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
<h2>Split design</h2>
<p>Six outer folds of 4 samples. All scanners and repeats of a sample stay together.
Component counts are chosen by grouped 5-fold CV inside each training set.</p>__splits__
<h2>Validation on source scanners</h2>
<p>Errors are in percentage points; bias is prediction minus reference.</p>__summary__
<h3>By scanner</h3>__byscanner__
<h3>Stability over 10 different fold assignments (RMSEP)</h3>__seeds__
<h2>Leakage check (diagnostic only)</h2>
<p>Same scan-level PLS model with 8 components. A random scan split shares samples between training and test.</p>__leakage__
<h2>Transfer to scanner 41</h2>
<p>Same held-out samples on scanners 3 and 41. Six standards per fold are chosen by Kennard-Stone
from training samples, and only they are used to fit the bias correction.</p>__standards__
__transfer__
<h3>Leave one standard out</h3>__loo__
<h2>Uncertainty on scanner 41</h2>
<p>Corrected minus unchanged MAE, 95% bootstrap interval over sample IDs. Negative favours correction.</p>__bootstrap__
<h2>Deployment rules</h2>
<p>RMSEP at most 1.2 times source RMSEP, absolute bias at most 0.5 times source RMSEP, better than the training mean,
and still passing when any standard is removed. These were proposed before any model was fitted.</p>__criteria__
<h2>Review flags</h2>
<p>Rules: repeat disagreement, PLS residual Q or T² above the 95th percentile of training data, or a prediction outside
the training range. They fire often and catch large errors only weakly.</p>__flags__
<h2>Failure investigation</h2>
<p>Sample 11 (TLC/SUM) and sample 22 (Starch/SUM) are under-predicted on every scanner, so the error follows the sample.</p>__failure__
<h2>Blind predictions</h2>__blind__
<h2>Still to come</h2>
<p>Prediction plot with sample IDs on hover and residuals by scanner.</p>
</body></html>
"""


def table(name, rows=None):
    df = pd.read_csv(OUT / f"{name}.csv")
    if rows:
        df = df.head(rows)
    return f'<div class="wrap">{df.to_html(index=False, border=0)}</div>'


def figure(name, alt):
    data = base64.b64encode((OUT / name).read_bytes()).decode()
    return f'<img alt="{alt}" src="data:image/png;base64,{data}">'


def main():
    parts = {
        "__standards__": table("transfer_standards"),
        "__transfer__": table("transfer_summary"),
        "__loo__": table("transfer_loo_summary"),
        "__splits__": table("splits"),
        "__summary__": table("cv_summary"),
        "__byscanner__": table("cv_by_scanner"),
        "__seeds__": table("seed_check"),
        "__leakage__": table("leakage"),
        "__bootstrap__": table("bootstrap"),
        "__criteria__": table("criteria"),
        "__flags__": table("flag_rates"),
        "__failure__": table("failure"),
        "__blind__": '<div class="wrap">' + pd.read_csv("predictions.csv").to_html(index=False, border=0) + "</div>",
        "__join__": table("audit_join"),
        "__values__": table("audit_values"),
        "__repeats__": table("audit_repeats", rows=8),
        "__scanners__": table("audit_scanners"),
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
