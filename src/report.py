"""Offline interactive report. Run after the other steps:  python -m src.report"""
import base64
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.load_data import load_dataset, read_scanner, scanner_id_from_name

OUT = Path("outputs")


def csv(name) -> pd.DataFrame:
    return pd.read_csv(OUT / f"{name}.csv")


def html_table(df) -> str:
    return f'<div class="wrap">{df.to_html(index=False, border=0, na_rep="")}</div>'


def image(data: bytes, alt) -> str:
    return f'<img alt="{alt}" src="data:image/png;base64,{base64.b64encode(data).decode()}">'


def grid_table() -> pd.DataFrame:
    grids = {scanner_id_from_name(p): read_scanner(p)[1] for p in Path("data").glob("*.csv")}
    return pd.DataFrame([{"scanner_id": s, "max_shift_vs_scanner_3": round(float(np.abs(g - grids[3]).max()), 4)}
                         for s, g in sorted(grids.items())])


def failure_figure(sample=11) -> str:
    meta, X, grid = load_dataset("data")
    scanners = [3, 4, 11, 22, 52, 41]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True)
    for ax, scanner in zip(axes.ravel(), scanners):
        rows = ((meta["sample_id"] == sample) & (meta["scanner_id"] == scanner)).to_numpy()
        ax.plot(grid, X[rows].T, lw=0.8)
        ax.set_title(f"sample {sample}, scanner {scanner}")
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110)
    plt.close(fig)
    return image(buffer.getvalue(), "Repeat spectra of the failure sample")


def plot_points() -> list[dict]:
    """Held-out predictions for the interactive plots."""
    cv = csv("cv_predictions")
    chosen = np.where(cv["target"] == "TLC/SUM", "SNV+PLS", "PLS")
    cv = pd.DataFrame(cv.loc[cv["method"].to_numpy() == chosen]).assign(method="source scanners")
    moved = csv("transfer_predictions")
    moved = moved[moved["method"] != "scanner 3"].assign(scanner_id=41)
    columns = ["target", "method", "scanner_id", "sample_id", "reference", "prediction"]
    points = pd.DataFrame(pd.concat([cv, moved], ignore_index=True), columns=columns)
    return points.round(3).to_dict(orient="records")


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NIR calibration transfer report</title>
<style>
:root{color-scheme:light;--bg:#fff;--ink:#17222b;--line:#cbd5dc;--accent:#0b6170;--note:#eef5f6}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#111a21;--ink:#e3ebf0;--line:#344551;--accent:#6cc4d0;--note:#192a31}}
body{background:var(--bg);color:var(--ink);font:16px/1.6 system-ui,sans-serif;max-width:62rem;margin:auto;padding:1.5rem}
h1,h2{line-height:1.25;color:var(--accent)} h2{margin-top:2.5rem;border-bottom:1px solid var(--line)}
.status{background:var(--note);border-left:4px solid var(--accent);padding:.8rem 1rem}
.wrap{overflow:auto;max-height:22rem} table{border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid var(--line);padding:.25rem .7rem;text-align:right}
img{max-width:100%;background:#fff} svg{width:100%;max-width:34rem;display:block} text{fill:var(--ink);font-size:11px}
circle{fill:var(--accent);opacity:.65} circle:hover{opacity:1;stroke:var(--ink)} line{stroke:var(--line)}
select{font:inherit;margin-right:1rem} #tip{min-height:1.6em;font-weight:600}
</style></head><body>
__BODY__
<script>
const DATA=__DATA__, $=id=>document.getElementById(id);
function el(svg,tag,attrs,text){const e=document.createElementNS("http://www.w3.org/2000/svg",tag);
  for(const k in attrs)e.setAttribute(k,attrs[k]); if(text!==undefined)e.textContent=text; svg.appendChild(e); return e}
function point(svg,x,y,d){const c=el(svg,"circle",{cx:x,cy:y,r:4.5});
  const msg=`sample ${d.sample_id}, scanner ${d.scanner_id}: reference ${d.reference}, predicted ${d.prediction}, error ${(d.prediction-d.reference).toFixed(2)}`;
  el(c,"title",{},msg); c.onmouseenter=c.onclick=()=>$("tip").textContent=msg}
function draw(){
  const rows=DATA.filter(d=>d.target===$("target").value&&d.method===$("method").value);
  const a=$("scatter"), b=$("resid"); a.textContent=b.textContent="";
  const all=rows.flatMap(d=>[d.reference,d.prediction]), lo=Math.min(...all), hi=Math.max(...all);
  const s=v=>40+(v-lo)/(hi-lo)*350;
  el(a,"line",{x1:s(lo),y1:430-s(lo),x2:s(hi),y2:430-s(hi)});
  [lo,hi].forEach(v=>{el(a,"text",{x:s(v)-10,y:410},v.toFixed(0)); el(a,"text",{x:4,y:430-s(v)},v.toFixed(0))});
  el(a,"text",{x:170,y:425},"reference (%)"); el(a,"text",{x:4,y:14},"predicted (%)");
  rows.forEach(d=>point(a,s(d.reference),430-s(d.prediction),d));
  const ids=[...new Set(rows.map(d=>d.scanner_id))].sort((p,q)=>p-q);
  const m=Math.max(...DATA.filter(d=>d.target===$("target").value).map(d=>Math.abs(d.prediction-d.reference)));
  const y=e=>150-e/m*125;
  [-m,0,m].forEach(v=>{el(b,"line",{x1:40,y1:y(v),x2:420,y2:y(v)}); el(b,"text",{x:4,y:y(v)+4},v.toFixed(0))});
  ids.forEach((id,i)=>{const x=40+(i+.5)*380/ids.length; el(b,"text",{x:x-22,y:295},"scanner "+id);
    rows.filter(d=>d.scanner_id===id).forEach(d=>point(b,x+(d.sample_id-15)*1.2,y(d.prediction-d.reference),d))});
}
$("target").onchange=$("method").onchange=draw; draw();
</script></body></html>
"""


def body() -> str:
    options = lambda values: "".join(f"<option>{v}</option>" for v in values)
    repeats = csv("audit_repeats").head(8)
    return f"""<h1>NIR calibration transfer across scanners</h1>
<div class="status"><strong>Recommendation: do not deploy on scanner 74 yet. Measure reference samples there and validate first.</strong><br>
Scanner 41 passes the deployment rules with bias correction, but a benefit from correction is not demonstrated.<br>
<strong>Main limitation:</strong> 24 samples and one rehearsal scanner; nothing validates scanner 74.</div>

<h2>1. Data audit</h2>
<p>30 samples x 3 repeats x 7 scanners = 630 scans; 504 labeled, 126 set aside (samples 2, 4, 13, 18, 21, 27).
Channels are matched by position. Values above 100% are kept (reflectance is relative to a standard). No scans are excluded.</p>
{html_table(csv("audit_join"))}{html_table(grid_table())}{html_table(csv("audit_values"))}
<p>Largest repeat disagreements, then source scanners against scanner 3:</p>{html_table(repeats)}{html_table(csv("audit_scanners"))}
{image((OUT / "repeats.png").read_bytes(), "Repeats within and across scanners")}

<h2>2. Calibration and split design</h2>
<p>Six folds of 4 samples, spread over the TLC range; all repeats and scanners of a sample stay together. Components are chosen
inside each training set. SNV was expected to reduce scanner offset and gain effects. It helped TLC/SUM, not Starch/SUM.</p>
{html_table(csv("splits"))}{html_table(csv("cv_summary"))}{html_table(csv("cv_by_scanner"))}
<p>Stability over 10 fold assignments, and the leakage diagnostic (not used for selection):</p>
{html_table(csv("seed_check"))}{html_table(csv("leakage"))}

<h2>Predictions and residuals</h2>
<p><label>Target <select id="target">{options(["TLC/SUM", "Starch/SUM"])}</select></label>
<label>View <select id="method">{options(["source scanners", "scanner 41 unchanged", "scanner 41 bias corrected"])}</select></label></p>
<p id="tip">Hover or tap a point to see its sample ID.</p>
<svg id="scatter" viewBox="0 0 430 430" role="img" aria-label="Predicted against reference"></svg>
<p>Residuals by scanner (prediction minus reference):</p>
<svg id="resid" viewBox="0 0 430 300" role="img" aria-label="Residuals by scanner"></svg>

<h2>3. Paired transfer comparison</h2>
<p>Same held-out samples on scanners 3 and 41. Six Kennard-Stone standards per fold fit the bias only.</p>
{html_table(csv("transfer_standards"))}{html_table(csv("transfer_summary"))}{html_table(csv("transfer_loo_summary"))}
<p>Removing a standard never changes the TLC/SUM fold verdict, but changes Starch/SUM in 4 of 36 cases.</p>

<h2>4. Errors and decision</h2>
<p>Corrected minus unchanged MAE, 95% bootstrap over sample IDs. Both intervals include zero, so no benefit is demonstrated
on 41, and these intervals say nothing direct about scanner 74.</p>{html_table(csv("bootstrap"))}
<p>Rules proposed before modelling: RMSEP at most 1.2 x source, absolute bias at most 0.5 x source RMSEP, better than the mean,
robust to removing a standard. Unchanged predictions pass too, so the rules are lenient.</p>{html_table(csv("criteria"))}
<h3>Failure: sample 11, TLC/SUM</h3>
<p>Its reference entry is 35.07. It is under-predicted on all six scanners, so the error follows the sample, not a scanner.
The spectra cannot show whether the reference is wrong; re-measure it.</p>{failure_figure()}{html_table(csv("failure"))}
<h3>Review rule</h3>
<p>Flag on repeat disagreement, PLS residual Q, T², or out-of-range prediction. It is only weakly selective.
Flagged cases are included in every metric.</p>{html_table(csv("flag_rates"))}
<h3>PLS or a spectral foundation model?</h3>
<p>Keep PLS. Adapting a foundation model would need: compatible pretraining range and resolution; many more independent labeled
samples; and a lower error than PLS on identical grouped splits and standards, on unseen scanners, by more than the uncertainty.</p>

<h2>5. Blind predictions</h2>
<p>Some Starch/SUM values are negative, which is impossible; they are left unclipped and flagged.</p>
{html_table(pd.read_csv("predictions.csv"))}"""


def main():
    page = PAGE.replace("__DATA__", json.dumps(plot_points())).replace("__BODY__", body())
    Path("report.html").write_text(page, encoding="utf-8")
    print("Wrote report.html")


if __name__ == "__main__":
    main()
