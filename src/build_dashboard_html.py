"""Build standalone zero-dependency HTML/SVG dashboard for Titanic Survival Study.

Outputs `dashboard/titanic_dashboard.html` — works offline or hosted on GitHub Pages.
"""

from __future__ import annotations

import json
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_PATH = os.path.join(BASE_DIR, "data", "processed", "titanic_cleaned.csv")
MODELS_PATH = os.path.join(BASE_DIR, "models", "model_results.json")
WEIGHTS_PATH = os.path.join(BASE_DIR, "models", "trained_weights.json")
OUT_HTML = os.path.join(BASE_DIR, "dashboard", "titanic_dashboard.html")


def build_html_dashboard() -> str:
    df = pd.read_csv(CLEAN_PATH)
    with open(MODELS_PATH, "r", encoding="utf-8") as f:
        models = json.load(f)
    with open(WEIGHTS_PATH, "r", encoding="utf-8") as f:
        weights = json.load(f)

    records = df[["Sex", "Pclass", "ClassLabel", "Age", "AgeGroup", "FamilyCategory", "Fare", "EmbarkedPort", "Survived", "HasCabin"]].to_dict(orient="records")
    payload = json.dumps({"records": records, "models": models, "weights": weights}, separators=(",", ":"))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Titanic Passenger Survival Study Dashboard</title>
<style>
  :root {{
    --bg: #0B1220; --card: #131C2E; --border: #24324D;
    --text: #F1F5F9; --muted: #94A3B8;
    --cyan: #38BDF8; --green: #22C55E; --rose: #F43F5E; --gold: #F59E0B;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'Segoe UI', system-ui, sans-serif; background: var(--bg); color: var(--text); line-height: 1.45; }}
  .topbar {{ height: 4px; background: linear-gradient(90deg, #0EA5E9, #38BDF8, #22C55E); }}
  .container {{ max-width: 1380px; margin: 0 auto; padding: 20px 26px 40px; }}
  header {{ display: flex; justify-content: space-between; align-items: flex-end; flex-wrap: wrap; gap: 16px; padding-bottom: 18px; border-bottom: 1px solid var(--border); }}
  .brand {{ display: flex; align-items: center; gap: 14px; }}
  .badge {{ background: #0EA5E9; color: #fff; font-weight: 900; letter-spacing: 1px; padding: 6px 12px; border-radius: 5px; font-size: 14px; }}
  h1 {{ font-size: 24px; font-weight: 800; }}
  .subtitle {{ color: var(--muted); font-size: 13px; margin-top: 2px; }}
  .tabs {{ display: flex; gap: 8px; }}
  .tab-btn {{ background: var(--card); border: 1px solid var(--border); color: var(--muted); padding: 8px 16px; border-radius: 7px; font-size: 13px; font-weight: 600; cursor: pointer; }}
  .tab-btn.active {{ background: #0EA5E9; color: #fff; border-color: #0EA5E9; }}
  .filters {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; margin: 18px 0; }}
  .fg label {{ display: block; font-size: 11px; text-transform: uppercase; letter-spacing: .7px; color: var(--muted); margin-bottom: 5px; font-weight: 700; }}
  select, input[type="number"] {{ width: 100%; background: #0B1220; border: 1px solid #334155; color: var(--text); padding: 7px 10px; border-radius: 6px; font-size: 13px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin-bottom: 18px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-left: 4px solid var(--cyan); border-radius: 10px; padding: 14px 16px; }}
  .kpi.green {{ border-left-color: var(--green); }}
  .kpi.rose {{ border-left-color: var(--rose); }}
  .kpi.gold {{ border-left-color: var(--gold); }}
  .kpi-lbl {{ font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: .7px; font-weight: 700; }}
  .kpi-val {{ font-size: 28px; font-weight: 800; margin: 4px 0 2px; }}
  .kpi-sub {{ font-size: 12px; color: #64748B; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 14px; }}
  .panel {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; }}
  .panel h2 {{ font-size: 15px; font-weight: 700; margin-bottom: 4px; }}
  .panel .psub {{ font-size: 12px; color: var(--muted); margin-bottom: 12px; }}
  .bar-row {{ display: grid; grid-template-columns: 140px 1fr 64px; align-items: center; gap: 10px; margin-bottom: 10px; font-size: 13px; }}
  .bar-track {{ background: #1E293B; border-radius: 5px; height: 18px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 5px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 8px 10px; text-align: left; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: .5px; }}
  .tab-sec {{ display: none; }}
  .tab-sec.active {{ display: block; }}
  .cm-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 10px; }}
  .cm-cell {{ border-radius: 8px; padding: 14px; text-align: center; }}
  .cm-num {{ font-size: 26px; font-weight: 800; }}
  .cm-lbl {{ font-size: 11px; color: #CBD5E1; text-transform: uppercase; }}
  .pred-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 16px; }}
  footer {{ margin-top: 20px; text-align: center; color: #64748B; font-size: 12px; }}
</style>
</head>
<body>
<div class="topbar"></div>
<div class="container">
  <header>
    <div class="brand">
      <div class="badge">TITANIC</div>
      <div>
        <h1>Passenger Survival Study Dashboard</h1>
        <div class="subtitle">Data Cleaning • Exploratory Analysis • Prediction Models • Live Survival Calculator</div>
      </div>
    </div>
    <div class="tabs">
      <button class="tab-btn active" data-tab="overview">Survival Explorer</button>
      <button class="tab-btn" data-tab="models">Prediction Models</button>
      <button class="tab-btn" data-tab="predictor">Live Predictor</button>
    </div>
  </header>

  <section id="tab-overview" class="tab-sec active">
    <div class="filters">
      <div class="fg"><label>Gender</label><select id="f-sex"><option value="ALL">All Genders</option><option value="female">Female</option><option value="male">Male</option></select></div>
      <div class="fg"><label>Passenger Class</label><select id="f-cls"><option value="ALL">All Classes</option><option value="1st Class">1st Class</option><option value="2nd Class">2nd Class</option><option value="3rd Class">3rd Class</option></select></div>
      <div class="fg"><label>Embarkation Port</label><select id="f-port"><option value="ALL">All Ports</option><option value="Southampton">Southampton</option><option value="Cherbourg">Cherbourg</option><option value="Queenstown">Queenstown</option></select></div>
      <div class="fg"><label>Age Group</label><select id="f-age"><option value="ALL">All Ages</option><option value="Child (0-11)">Child (0-11)</option><option value="Teen (12-17)">Teen (12-17)</option><option value="Young Adult (18-29)">Young Adult (18-29)</option><option value="Adult (30-54)">Adult (30-54)</option><option value="Senior (55+)">Senior (55+)</option></select></div>
    </div>

    <div class="kpis">
      <div class="kpi"><div class="kpi-lbl">Passengers</div><div class="kpi-val" id="k-total">-</div><div class="kpi-sub" id="k-total-sub">-</div></div>
      <div class="kpi green"><div class="kpi-lbl">Survived</div><div class="kpi-val" id="k-surv">-</div><div class="kpi-sub" id="k-died-sub">-</div></div>
      <div class="kpi" id="k-rate-card"><div class="kpi-lbl">Survival Rate</div><div class="kpi-val" id="k-rate">-</div><div class="kpi-sub">Selected cohort</div></div>
      <div class="kpi gold"><div class="kpi-lbl">Average Age</div><div class="kpi-val" id="k-age">-</div><div class="kpi-sub">Imputed by Title & Class</div></div>
      <div class="kpi"><div class="kpi-lbl">Average Fare</div><div class="kpi-val" id="k-fare">-</div><div class="kpi-sub">Ticket fare (£)</div></div>
    </div>

    <div class="grid-2">
      <div class="panel"><h2>Survival Rate by Gender</h2><div class="psub">Share of passengers surviving within each gender</div><div id="c-sex"></div></div>
      <div class="panel"><h2>Survival Rate by Passenger Class</h2><div class="psub">1st Class vs. 2nd Class vs. 3rd Class survival</div><div id="c-cls"></div></div>
    </div>
    <div class="grid-2">
      <div class="panel"><h2>Survival Rate by Age Group</h2><div class="psub">Evacuation priority across life stages</div><div id="c-age"></div></div>
      <div class="panel"><h2>Survival Rate by Family Size</h2><div class="psub">Solo travelers vs. small (2–4) and large (5+) families</div><div id="c-fam"></div></div>
    </div>
  </section>

  <section id="tab-models" class="tab-sec">
    <div style="height:16px;"></div>
    <div class="grid-2">
      <div class="panel">
        <h2>Classifier Leaderboard (80/20 Split)</h2>
        <div class="psub">17 engineered features • Ranked by ROC-AUC</div>
        <table id="t-models"><thead><tr><th>Model</th><th>Acc</th><th>Prec</th><th>Rec</th><th>F1</th><th>AUC</th></tr></thead><tbody></tbody></table>
      </div>
      <div class="panel">
        <h2>ROC Curves Comparison</h2>
        <div class="psub">True Positive Rate vs. False Positive Rate</div>
        <div id="roc-svg"></div>
      </div>
    </div>
    <div class="grid-2">
      <div class="panel">
        <h2>Top Predictive Features (Logistic Weights)</h2>
        <div class="psub">Green increases survival odds • Rose decreases odds</div>
        <div id="c-feats"></div>
      </div>
      <div class="panel">
        <h2>Confusion Matrix (Best Model)</h2>
        <div class="psub" id="cm-sub">-</div>
        <div class="cm-grid" id="cm-box"></div>
      </div>
    </div>
    <div class="panel">
      <h2>K-Means Passenger Segments (k = 4)</h2>
      <div class="psub">Unsupervised profiling by class, age, family size, fare & gender</div>
      <table id="t-clusters"><thead><tr><th>Segment</th><th>Count</th><th>Survival %</th><th>Avg Class</th><th>Avg Age</th><th>Avg Fare</th><th>Female %</th></tr></thead><tbody></tbody></table>
    </div>
  </section>

  <section id="tab-predictor" class="tab-sec">
    <div style="height:16px;"></div>
    <div class="panel">
      <h2>Live Passenger Survival Calculator</h2>
      <div class="psub">Runs the trained Logistic Regression classifier directly in your browser</div>
      <div class="pred-grid">
        <div class="fg"><label>Sex</label><select id="p-sex"><option value="female">Female</option><option value="male">Male</option></select></div>
        <div class="fg"><label>Passenger Class</label><select id="p-cls"><option value="1">1st Class</option><option value="2">2nd Class</option><option value="3">3rd Class</option></select></div>
        <div class="fg"><label>Title</label><select id="p-title"><option value="Mrs">Mrs</option><option value="Miss">Miss</option><option value="Master">Master</option><option value="Mr">Mr</option><option value="Rare">Rare</option></select></div>
        <div class="fg"><label>Age (Years)</label><input type="number" id="p-age" value="28" min="1" max="80"></div>
        <div class="fg"><label>Siblings / Spouses (SibSp)</label><input type="number" id="p-sib" value="0" min="0" max="5"></div>
        <div class="fg"><label>Parents / Children (Parch)</label><input type="number" id="p-parch" value="0" min="0" max="4"></div>
        <div class="fg"><label>Ticket Fare (£)</label><input type="number" id="p-fare" value="45" min="5" max="500"></div>
        <div class="fg"><label>Embarkation Port</label><select id="p-emb"><option value="C">Cherbourg (C)</option><option value="S">Southampton (S)</option><option value="Q">Queenstown (Q)</option></select></div>
        <div class="fg"><label>Cabin Recorded?</label><select id="p-cab"><option value="1">Yes</option><option value="0">No</option></select></div>
      </div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:14px;">
        <div class="kpi" id="pr-card1"><div class="kpi-lbl">Estimated Survival Probability</div><div class="kpi-val" id="pr-prob">-</div><div class="kpi-sub">Logistic Regression Model</div></div>
        <div class="kpi" id="pr-card2"><div class="kpi-lbl">Predicted Outcome</div><div class="kpi-val" id="pr-verdict" style="font-size:22px;padding-top:6px;">-</div><div class="kpi-sub">Threshold: 50%</div></div>
      </div>
    </div>
  </section>

  <footer>Titanic Passenger Survival Study • Self-contained HTML Dashboard • Synthetic Sample Manifest (n=1,200)</footer>
</div>

<script>
const DATA = {payload};
const recs = DATA.records;

function colorForRate(r) {{
  return r >= 60 ? '#22C55E' : (r >= 35 ? '#38BDF8' : '#F43F5E');
}}

function renderRateBars(elId, arr, key, order=null) {{
  const map = {{}};
  arr.forEach(r => {{
    const k = r[key];
    if (!map[k]) map[k] = {{s:0, t:0}};
    map[k].t += 1; map[k].s += r.Survived;
  }});
  let keys = order ? order.filter(k => map[k]) : Object.keys(map).sort((a,b) => (map[b].s/map[b].t)-(map[a].s/map[a].t));
  const el = document.getElementById(elId);
  if (!keys.length) {{ el.innerHTML = '<div style="color:#64748B">No matching passengers</div>'; return; }}
  el.innerHTML = keys.map(k => {{
    const rate = map[k].s / map[k].t * 100;
    const lbl = k.charAt(0).toUpperCase() + k.slice(1);
    return `<div class="bar-row">
      <div>${{lbl}}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${{rate.toFixed(1)}}%;background:${{colorForRate(rate)}}"></div></div>
      <div style="text-align:right;font-weight:700">${{rate.toFixed(1)}}%</div>
    </div>`;
  }}).join('');
}}

function updateOverview() {{
  const sx = document.getElementById('f-sex').value;
  const cl = document.getElementById('f-cls').value;
  const pt = document.getElementById('f-port').value;
  const ag = document.getElementById('f-age').value;
  const arr = recs.filter(r =>
    (sx==='ALL'||r.Sex===sx) && (cl==='ALL'||r.ClassLabel===cl) &&
    (pt==='ALL'||r.EmbarkedPort===pt) && (ag==='ALL'||r.AgeGroup===ag)
  );
  const n = arr.length;
  const surv = arr.reduce((a,r)=>a+r.Survived, 0);
  const rate = n ? surv/n*100 : 0;
  const avgAge = n ? arr.reduce((a,r)=>a+r.Age, 0)/n : 0;
  const avgFare = n ? arr.reduce((a,r)=>a+r.Fare, 0)/n : 0;
  document.getElementById('k-total').textContent = n.toLocaleString();
  document.getElementById('k-total-sub').textContent = `${{recs.length.toLocaleString()}} total manifest`;
  document.getElementById('k-surv').textContent = surv.toLocaleString();
  document.getElementById('k-died-sub').textContent = `${{(n-surv).toLocaleString()}} did not survive`;
  document.getElementById('k-rate').textContent = `${{rate.toFixed(1)}}%`;
  document.getElementById('k-rate-card').style.borderLeftColor = colorForRate(rate);
  document.getElementById('k-age').textContent = `${{avgAge.toFixed(1)}} yrs`;
  document.getElementById('k-fare').textContent = `£${{avgFare.toFixed(2)}}`;

  renderRateBars('c-sex', arr, 'Sex', ['female','male']);
  renderRateBars('c-cls', arr, 'ClassLabel', ['1st Class','2nd Class','3rd Class']);
  renderRateBars('c-age', arr, 'AgeGroup', ['Child (0-11)','Teen (12-17)','Young Adult (18-29)','Adult (30-54)','Senior (55+)']);
  renderRateBars('c-fam', arr, 'FamilyCategory', ['Small (2-4)','Solo','Large (5+)']);
}}

function renderModelsTab() {{
  const ms = DATA.models.models;
  document.querySelector('#t-models tbody').innerHTML = ms.map(m =>
    `<tr><td><b>${{m.model}}</b></td><td>${{m.accuracy.toFixed(3)}}</td><td>${{m.precision.toFixed(3)}}</td><td>${{m.recall.toFixed(3)}}</td><td>${{m.f1.toFixed(3)}}</td><td style="color:#38BDF8;font-weight:700">${{m.roc_auc.toFixed(3)}}</td></tr>`
  ).join('');
  const W=460, H=240, L=38, R=14, T=12, B=26, pw=W-L-R, ph=H-T-B;
  const cols = ['#38BDF8','#22C55E','#F59E0B','#A855F7'];
  const paths = ms.map((m,i) => {{
    const d = m.roc_curve.map((p,idx)=>`${{idx===0?'M':'L'}}${{(L+p.fpr*pw).toFixed(1)}},${{(T+(1-p.tpr)*ph).toFixed(1)}}`).join(' ');
    return `<path d="${{d}}" fill="none" stroke="${{cols[i]}}" stroke-width="2.4"/>`;
  }}).join('');
  document.getElementById('roc-svg').innerHTML = `<svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%;height:auto;">
    <line x1="${{L}}" y1="${{T+ph}}" x2="${{W-R}}" y2="${{T}}" stroke="#475569" stroke-dasharray="5,5" stroke-width="1.5"/>
    <rect x="${{L}}" y="${{T}}" width="${{pw}}" height="${{ph}}" fill="none" stroke="#24324D"/>
    ${{paths}}
    <text x="${{L+pw/2}}" y="${{H-6}}" fill="#94A3B8" font-size="11" text-anchor="middle">False Positive Rate</text>
  </svg>`;
  const feats = DATA.models.top_features.slice(0, 8);
  const mx = Math.max(...feats.map(f=>f.abs_weight));
  document.getElementById('c-feats').innerHTML = feats.map(f =>
    `<div class="bar-row" style="grid-template-columns:130px 1fr 64px;">
      <div>${{f.feature}}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${{(f.abs_weight/mx*100).toFixed(1)}}%;background:${{f.weight>=0?'#22C55E':'#F43F5E'}}"></div></div>
      <div style="text-align:right;font-weight:700;color:${{f.weight>=0?'#22C55E':'#F43F5E'}}">${{f.weight>=0?'+':''}}${{f.weight.toFixed(2)}}</div>
    </div>`
  ).join('');
  const best = ms.reduce((a,b)=>b.roc_auc>a.roc_auc?b:a);
  const cm = best.confusion_matrix;
  document.getElementById('cm-sub').textContent = `${{best.model}} (AUC = ${{best.roc_auc.toFixed(3)}})`;
  document.getElementById('cm-box').innerHTML = `
    <div class="cm-cell" style="background:#0F4C81"><div class="cm-num">${{cm.tn}}</div><div class="cm-lbl">True Negative</div></div>
    <div class="cm-cell" style="background:#7F1D1D"><div class="cm-num">${{cm.fp}}</div><div class="cm-lbl">False Positive</div></div>
    <div class="cm-cell" style="background:#7F1D1D"><div class="cm-num">${{cm.fn}}</div><div class="cm-lbl">False Negative</div></div>
    <div class="cm-cell" style="background:#14532D"><div class="cm-num">${{cm.tp}}</div><div class="cm-lbl">True Positive</div></div>`;
  document.querySelector('#t-clusters tbody').innerHTML = DATA.models.clusters.map(c =>
    `<tr><td><b>${{c.name}}</b></td><td>${{c.count}}</td><td style="color:${{colorForRate(c.survival_rate_pct)}};font-weight:700">${{c.survival_rate_pct}}%</td><td>${{c.avg_pclass}}</td><td>${{c.avg_age}}</td><td>£${{c.avg_fare}}</td><td>${{c.female_pct}}%</td></tr>`
  ).join('');
}}

function runPred() {{
  const w = DATA.weights;
  const sex = document.getElementById('p-sex').value;
  const cls = Number(document.getElementById('p-cls').value);
  const title = document.getElementById('p-title').value;
  const age = Number(document.getElementById('p-age').value);
  const sib = Number(document.getElementById('p-sib').value);
  const parch = Number(document.getElementById('p-parch').value);
  const fare = Number(document.getElementById('p-fare').value);
  const emb = document.getElementById('p-emb').value;
  const cab = Number(document.getElementById('p-cab').value);
  const fam = sib + parch + 1;
  const x = [sex==='female'?1:0, cls===1?1:0, cls===2?1:0, age, age<12?1:0, sib, parch, fam, fam===1?1:0, Math.log1p(Math.max(0,fare)), cab, emb==='C'?1:0, emb==='Q'?1:0];
  w.meta.titles.forEach(t => x.push(title===t?1:0));
  let logit = w.logistic_intercept;
  for (let i=0;i<x.length;i++) logit += ((x[i]-w.scaler_mean[i])/w.scaler_std[i])*w.logistic_weights[i];
  const prob = 1 / (1 + Math.exp(-Math.max(-35, Math.min(35, logit))));
  const ok = prob >= 0.5;
  const col = ok ? '#22C55E' : '#F43F5E';
  document.getElementById('pr-prob').textContent = `${{(prob*100).toFixed(1)}}%`;
  document.getElementById('pr-prob').style.color = col;
  document.getElementById('pr-verdict').textContent = ok ? 'LIKELY SURVIVED' : 'UNLIKELY TO SURVIVE';
  document.getElementById('pr-verdict').style.color = col;
  document.getElementById('pr-card1').style.borderLeftColor = col;
  document.getElementById('pr-card2').style.borderLeftColor = col;
}}

['f-sex','f-cls','f-port','f-age'].forEach(id => document.getElementById(id).addEventListener('change', updateOverview));
['p-sex','p-cls','p-title','p-age','p-sib','p-parch','p-fare','p-emb','p-cab'].forEach(id => document.getElementById(id).addEventListener('input', runPred));
document.querySelectorAll('.tab-btn').forEach(btn => btn.addEventListener('click', () => {{
  document.querySelectorAll('.tab-btn').forEach(b=>b.classList.remove('active'));
  document.querySelectorAll('.tab-sec').forEach(s=>s.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById('tab-'+btn.dataset.tab).classList.add('active');
}}));

updateOverview(); renderModelsTab(); runPred();
</script>
</body>
</html>"""
    os.makedirs(os.path.dirname(OUT_HTML), exist_ok=True)
    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html)
    return OUT_HTML


def main() -> None:
    p = build_html_dashboard()
    print(f"Built standalone interactive HTML dashboard: {p} ({os.path.getsize(p)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
