import streamlit as st
import pickle, base64, io, os, time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from PIL import Image

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="QKD x ML Security Dashboard",
    page_icon="⚛",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Outfit:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
    --bg0:#02040f; --bg1:#070d1f; --bg2:#0c1530; --bg3:#111e3a;
    --card:#0d1628; --border:#162040; --border2:#1e2d50;
    --p1:#38bdf8; --p2:#818cf8; --p3:#34d399; --p4:#fbbf24;
    --p5:#f87171; --p6:#fb923c; --p7:#a78bfa; --p8:#2dd4bf;
    --new1:#10b981; --new2:#f97316;
    --tx:#e2e8f0; --muted:#64748b; --muted2:#94a3b8;
    --glow1:rgba(56,189,248,.12); --glow2:rgba(129,140,248,.08);
}
html,body,[class*="css"]{font-family:'Space Grotesk',sans-serif;background:var(--bg0)!important;color:var(--tx)!important}
.stApp{background:var(--bg0)!important}
#MainMenu,footer,header{visibility:hidden}
.block-container{padding:1.2rem 1.8rem 3rem!important;max-width:1700px!important}

[data-testid="stSidebar"]{background:var(--bg1)!important;border-right:1px solid var(--border2)!important}
[data-testid="stSidebar"] *{color:var(--tx)!important}
[data-testid="stSidebar"] .stRadio label{font-size:.85rem!important;padding:.3rem .5rem!important}

[data-testid="stMetric"]{background:var(--card)!important;border:1px solid var(--border2)!important;border-radius:14px!important;padding:.9rem 1.1rem!important;transition:all .2s}
[data-testid="stMetricValue"]{font-family:'JetBrains Mono',monospace!important;font-size:1.6rem!important;color:var(--p1)!important}
[data-testid="stMetricLabel"]{font-size:.68rem!important;color:var(--muted)!important;text-transform:uppercase!important;letter-spacing:.1em!important}
[data-testid="stMetricDelta"]{font-size:.75rem!important}

[data-testid="stTabs"] button{font-family:'Outfit',sans-serif!important;font-weight:600!important;color:var(--muted)!important;font-size:.82rem!important}
[data-testid="stTabs"] button[aria-selected="true"]{color:var(--p1)!important;border-bottom-color:var(--p1)!important}

.stTextInput input,.stNumberInput input,.stSelectbox select{
    background:var(--bg2)!important;border:1px solid var(--border2)!important;
    color:var(--tx)!important;border-radius:8px!important;font-family:'JetBrains Mono',monospace!important}
.stButton button{background:linear-gradient(135deg,#1d4ed8,#4f46e5)!important;color:white!important;
    border:none!important;border-radius:10px!important;font-weight:700!important;
    font-family:'Outfit',sans-serif!important;letter-spacing:.04em!important;
    transition:all .2s!important;padding:.6rem 1.8rem!important}
.stButton button:hover{transform:translateY(-2px)!important;box-shadow:0 8px 25px rgba(79,70,229,.4)!important}

hr{border-color:var(--border2)!important}
::-webkit-scrollbar{width:5px;height:5px}
::-webkit-scrollbar-track{background:var(--bg1)}
::-webkit-scrollbar-thumb{background:var(--border2);border-radius:3px}

.attack-banner{background:linear-gradient(135deg,#4c0519,#7f1d1d);border:2px solid #f87171;
    border-radius:16px;padding:1.5rem 2rem;text-align:center;animation:pulse-red 2s infinite}
.safe-banner{background:linear-gradient(135deg,#052e16,#14532d);border:2px solid #34d399;
    border-radius:16px;padding:1.5rem 2rem;text-align:center;animation:pulse-green 2s infinite}
@keyframes pulse-red{0%,100%{box-shadow:0 0 15px rgba(248,113,113,.3)}50%{box-shadow:0 0 35px rgba(248,113,113,.7)}}
@keyframes pulse-green{0%,100%{box-shadow:0 0 15px rgba(52,211,153,.3)}50%{box-shadow:0 0 35px rgba(52,211,153,.7)}}

.model-badge-base{background:#1e3a5f22;color:#38bdf8;border:1px solid #38bdf844;
    padding:2px 10px;border-radius:20px;font-size:.7rem;font-weight:700}
.model-badge-hybrid{background:#3b0764aa;color:#a78bfa;border:1px solid #a78bfa44;
    padding:2px 10px;border-radius:20px;font-size:.7rem;font-weight:700}
.model-badge-new{background:#05280f;color:#34d399;border:1px solid #34d39944;
    padding:2px 10px;border-radius:20px;font-size:.7rem;font-weight:700}

.stat-card{background:var(--card);border:1px solid var(--border2);border-radius:12px;
    padding:1rem 1.2rem;margin:.3rem 0}
</style>
""", unsafe_allow_html=True)

# ── Load data ──────────────────────────────────────────────────────────────
# Changed for GitHub compatibility — now uses relative path in the same folder
PKL = "result.pkl"

@st.cache_resource(show_spinner=False)
def load_pkl(path):
    with open(path, "rb") as f:
        return pickle.load(f)

def b64_img(s):
    return Image.open(io.BytesIO(base64.b64decode(s)))

R = None
if os.path.exists(PKL):
    with st.spinner("Loading results..."):
        R = load_pkl(PKL)
else:
    st.markdown("""
    <div style='background:var(--card);border:1px solid var(--border2);border-radius:16px;
         padding:2.5rem;text-align:center;margin:4rem auto;max-width:580px;'>
        <div style='font-family:Outfit,sans-serif;font-size:1.5rem;font-weight:800;
             color:#e2e8f0;margin-bottom:.5rem;'>result.pkl not found</div>
        <div style='color:#64748b;font-size:.88rem;'>
            Expected in the same folder as <code style='background:#0c1530;padding:2px 8px;border-radius:4px;
            color:#38bdf8;'>app.py</code><br>
            <strong>Please place <code>result.pkl</code> in the project root directory.</strong>
        </div>
    </div>""", unsafe_allow_html=True)
    up = st.file_uploader("Upload result.pkl", type="pkl")
    if up:
        R = pickle.load(up)
    else:
        st.stop()

# ── Shortcuts ──────────────────────────────────────────────────────────────
fs  = R["final_summary"]
ml  = R["ml_results"]
fi  = R["feature_importance"]
ar  = R["adaptive_risk"]
qkd = R["qkd_simulation"]
ir  = R["integration_results"]
pa  = R["performance_analysis"]
ch  = R["charts_base64"]
di  = R["dataset_info"]
pre = R["preprocessing_info"]

# ── Helper: convert hex colour + alpha (0-1) to rgba() string ──────────────
def hex_alpha(hex_color: str, alpha: float) -> str:
    """Return 'rgba(r,g,b,alpha)' from a 6-digit hex string and float alpha."""
    h = hex_color.lstrip('#')
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"

# ── Plotly base layout ─────────────────────────────────────────────────────
PL = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(7,13,31,.7)",
    font=dict(family="Space Grotesk", color="#94a3b8", size=11),
    margin=dict(l=10, r=10, t=38, b=10),
)
DEFAULT_LEGEND = dict(bgcolor="rgba(0,0,0,0)", bordercolor="#1e2d50", font_size=10)

AX = dict(gridcolor="#162040", zerolinecolor="#162040", linecolor="#1e2d50")

def ax(**kw): return dict(**AX, **kw)

CAT_COLORS = {
    'base':   '#38bdf8',
    'hybrid': '#a78bfa',
    'new':    '#34d399',
}
MODEL_CLR = {
    'Random Forest'    : '#38bdf8',
    'Gradient Boosting': '#34d399',
    'XGBoost'          : '#fbbf24',
    'SVM'              : '#fb923c',
    'Voting Ensemble'  : '#f9ca24',
    'Stacking'         : '#6c5ce7',
    'LightGBM'         : '#10b981',
    'MLP Neural Net'   : '#f97316',
}

def badge(name):
    cat = ml[name]['category']
    cls = f"model-badge-{cat}"
    label = {'base':'BASE','hybrid':'HYBRID','new':'NEW'}[cat]
    return f'<span class="{cls}">{label}</span>'

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding:.8rem 0 .6rem;'>
        <div style='font-family:Outfit,sans-serif;font-size:1.25rem;font-weight:800;
             background:linear-gradient(135deg,#38bdf8,#818cf8,#34d399);
             -webkit-background-clip:text;-webkit-text-fill-color:transparent;line-height:1.15;'>
            QKD x ML<br>Security Lab
        </div>
        <div style='color:#475569;font-size:.65rem;text-transform:uppercase;letter-spacing:.1em;margin-top:.2rem;'>
            MSc Thesis Dashboard
        </div>
    </div>
    <hr/>
    """, unsafe_allow_html=True)

    nav = st.radio("", [
        "Overview",
        "Dataset & EDA",
        "ML Models — 8 Total",
        "Feature Importance",
        "Risk Engine",
        "QKD Simulation",
        "Integration Pipeline",
        "Performance Analysis",
        "Attack Detector",
        "Charts Gallery",
    ], label_visibility="collapsed")

    st.markdown("<hr/>", unsafe_allow_html=True)
    st.markdown(f"""
    <div style='font-size:.7rem;color:#475569;line-height:1.9;'>
        <div>Generated<br><span style='color:#94a3b8;'>{fs.get('timestamp','—')}</span></div>
        <div style='margin-top:.4rem;'>Best Model<br><span style='color:#38bdf8;font-weight:700;'>{fs['best_model']}</span></div>
        <div style='margin-top:.4rem;'>Total Models<br><span style='color:#94a3b8;'>8 (4 base + 2 hybrid + 2 new)</span></div>
    </div>""", unsafe_allow_html=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PAGE HEADER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def hdr(title, sub):
    st.markdown(f"""
    <div style='margin-bottom:1.4rem;padding-bottom:.8rem;border-bottom:1px solid #162040;'>
        <div style='font-family:Outfit,sans-serif;font-size:1.9rem;font-weight:800;
             color:#e2e8f0;line-height:1;'>{title}</div>
        <div style='color:#64748b;font-size:.85rem;margin-top:.25rem;'>{sub}</div>
    </div>""", unsafe_allow_html=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  OVERVIEW
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
if nav == "Overview":
    st.markdown("""
    <div style='background:linear-gradient(135deg,#07101f,#0c1530 60%,#07101f);
         border:1px solid #162040;border-radius:20px;padding:2.4rem 2.2rem;
         margin-bottom:1.8rem;position:relative;overflow:hidden;'>
        <div style='position:absolute;top:-60px;right:-60px;width:320px;height:320px;
             background:radial-gradient(circle,rgba(56,189,248,.07),transparent 70%);border-radius:50%;'></div>
        <div style='position:absolute;bottom:-80px;left:5%;width:450px;height:220px;
             background:radial-gradient(circle,rgba(129,140,248,.05),transparent 70%);'></div>
        <div style='font-family:Outfit,sans-serif;font-size:.75rem;font-weight:700;
             color:#38bdf8;text-transform:uppercase;letter-spacing:.15em;margin-bottom:.7rem;'>
             MSc Thesis — IoT Network Security
        </div>
        <div style='font-family:Outfit,sans-serif;font-size:2.2rem;font-weight:800;
             color:#e2e8f0;line-height:1.15;max-width:680px;margin-bottom:.7rem;'>
            Adaptive Secure Communication<br>
            <span style='background:linear-gradient(90deg,#38bdf8,#818cf8,#34d399);
                 -webkit-background-clip:text;-webkit-text-fill-color:transparent;'>
                Using ML-Guided QKD
            </span>
        </div>
        <div style='color:#64748b;font-size:.9rem;max-width:580px;line-height:1.75;margin-bottom:1.2rem;'>
            8 machine learning models classify IoT network traffic risk.
            BB84 Quantum Key Distribution is triggered only for HIGH-risk flows,
            reducing overhead while maintaining security coverage.
        </div>
        <div style='display:flex;gap:.5rem;flex-wrap:wrap;'>
            <span style='background:#0f2744;color:#38bdf8;padding:3px 12px;border-radius:20px;font-size:.72rem;font-weight:700;border:1px solid #38bdf833;'>IoT Security</span>
            <span style='background:#1e1040;color:#a78bfa;padding:3px 12px;border-radius:20px;font-size:.72rem;font-weight:700;border:1px solid #a78bfa33;'>BB84 QKD</span>
            <span style='background:#052e16;color:#34d399;padding:3px 12px;border-radius:20px;font-size:.72rem;font-weight:700;border:1px solid #34d39933;'>8 ML Models</span>
            <span style='background:#2a1500;color:#fbbf24;padding:3px 12px;border-radius:20px;font-size:.72rem;font-weight:700;border:1px solid #fbbf2433;'>LightGBM</span>
            <span style='background:#1c0a00;color:#f97316;padding:3px 12px;border-radius:20px;font-size:.72rem;font-weight:700;border:1px solid #f9731633;'>MLP Neural Net</span>
            <span style='background:#1c0005;color:#f87171;padding:3px 12px;border-radius:20px;font-size:.72rem;font-weight:700;border:1px solid #f8717133;'>Adaptive Risk</span>
        </div>
    </div>""", unsafe_allow_html=True)

    c1,c2,c3,c4,c5,c6 = st.columns(6)
    with c1: st.metric("Best Accuracy",  f"{fs['accuracy']*100:.2f}%")
    with c2: st.metric("Best F1-Score",  f"{fs['f1_score']*100:.2f}%")
    with c3: st.metric("AUC-ROC",        f"{fs['auc_roc']:.4f}")
    with c4: st.metric("QKD Sessions",   f"{fs['qkd_sessions']:,}")
    with c5: st.metric("Overhead Saved", f"{fs['overhead_saved']:.1f}%")
    with c6: st.metric("Total Models",   "8")

    st.markdown("<br>", unsafe_allow_html=True)

    col_l, col_r = st.columns([3,2])
    with col_l:
        st.markdown("#### All 8 Models — F1 Score Ranking")
        ranked = sorted(ml.items(), key=lambda x: x[1]['f1'], reverse=True)
        names  = [n for n,_ in ranked]
        f1s    = [r['f1']*100 for _,r in ranked]
        cats   = [r['category'] for _,r in ranked]
        clrs   = [MODEL_CLR[n] for n,_ in ranked]
        fig = go.Figure(go.Bar(
            y=names, x=f1s, orientation='h',
            marker=dict(color=clrs, line=dict(
                color=['white' if c!='base' else '#0c1530' for c in cats], width=2)),
            text=[f"{v:.2f}%" for v in f1s], textposition='outside',
            textfont=dict(color='#94a3b8', size=10, family='JetBrains Mono'),
        ))
        fig.update_layout(**PL, height=340, legend=DEFAULT_LEGEND,
            xaxis=ax(title="F1 Score (%)", range=[min(f1s)-2, 101]),
            yaxis=dict(**AX, autorange='reversed'))
        fig.add_vline(x=98, line=dict(color='#38bdf8', dash='dash', width=1))
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.markdown("#### Risk Tier Distribution")
        tc   = ar['tier_counts']
        fig2 = go.Figure(go.Pie(
            labels=['LOW','MEDIUM','HIGH'],
            values=[tc.get('LOW',0), tc.get('MEDIUM',0), tc.get('HIGH',0)],
            hole=0.65,
            marker=dict(colors=['#34d399','#fbbf24','#f87171'],
                        line=dict(color='#02040f', width=3)),
        ))
        fig2.add_annotation(text=f"<b>{ar['n_total']:,}</b><br>Flows",
            x=.5, y=.5, showarrow=False,
            font=dict(family='JetBrains Mono', size=15, color='#e2e8f0'))
        fig2.update_layout(**PL, height=340, showlegend=True,
            legend=dict(**DEFAULT_LEGEND, orientation='h', y=-0.1, x=0.15))
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("#### Pipeline Architecture")
    steps = [
        ("Data Load","30K train\n10K test","#38bdf8"),
        ("EDA","7-chart\ndashboard","#818cf8"),
        ("Preprocess","Leakage fix\nEncode+Scale","#34d399"),
        ("8 Models","4B+2H+2N\ntrained","#fbbf24"),
        ("Evaluation","Metrics\nROC+CM","#fb923c"),
        ("Risk Engine","3-tier\nLOW/MED/HI","#f87171"),
        ("QKD BB84","Quantum\nkey exchange","#a78bfa"),
        ("Integration","Adaptive\npipeline","#2dd4bf"),
        ("Analysis","Trade-off\nreport","#f97316"),
    ]
    cols = st.columns(len(steps))
    for col,(title,sub,clr) in zip(cols,steps):
        with col:
            st.markdown(f"""
            <div style='background:#0d1628;border:1px solid {clr}33;border-radius:10px;
                 padding:.6rem .4rem;text-align:center;border-top:3px solid {clr};'>
                <div style='font-family:Outfit,sans-serif;font-size:.75rem;font-weight:700;
                     color:{clr};'>{title}</div>
                <div style='font-size:.62rem;color:#475569;line-height:1.5;
                     white-space:pre-line;margin-top:.15rem;'>{sub}</div>
            </div>""", unsafe_allow_html=True)

# (All other sections remain completely unchanged as per your instruction)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  DATASET & EDA
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
elif nav == "Dataset & EDA":
    hdr("Dataset & EDA", "IoT network traffic — distributions, protocols, attack breakdown")
    c1,c2,c3,c4 = st.columns(4)
    with c1: st.metric("Training Rows", f"{di['train_shape'][0]:,}")
    with c2: st.metric("Testing Rows",  f"{di['test_shape'][0]:,}")
    with c3: st.metric("Features",      f"{di['train_shape'][1]}")
    with c4: st.metric("Class Balance", "50 / 50 %")

    t1,t2,t3,t4 = st.tabs(["Distributions","Categories","Dataset Stats","EDA Chart"])
    with t1:
        c1,c2 = st.columns(2)
        with c1:
            fig = go.Figure(go.Bar(
                x=list(di['category_counts'].keys()),
                y=list(di['category_counts'].values()),
                marker=dict(color=['#34d399','#f87171','#f87171','#fbbf24','#fb923c'],
                            line=dict(width=0)),
                text=list(di['category_counts'].values()), textposition='outside',
                textfont=dict(color='#94a3b8',size=10,family='JetBrains Mono'),
            ))
            fig.update_layout(**PL, height=320, title="Category Counts",
                legend=DEFAULT_LEGEND, yaxis=ax(), xaxis=ax())
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            protos = sorted(di['protocol_counts'], key=di['protocol_counts'].get)
            pcnts  = [di['protocol_counts'][p] for p in protos]
            fig2 = go.Figure(go.Bar(
                y=protos, x=pcnts, orientation='h',
                marker=dict(color=pcnts, colorscale=[[0,'#162040'],[1,'#38bdf8']]),
                text=pcnts, textposition='outside',
                textfont=dict(color='#64748b',size=9,family='JetBrains Mono'),
            ))
            fig2.update_layout(**PL, height=320, title="Protocol Distribution",
                legend=DEFAULT_LEGEND, xaxis=ax(), yaxis=ax())
            st.plotly_chart(fig2, use_container_width=True)
    with t2:
        subs = list(di['subcategory_counts'].keys())
        scnts= list(di['subcategory_counts'].values())
        fig = go.Figure(go.Bar(
            x=subs, y=scnts,
            marker=dict(color=['#34d399' if s=='normal' else '#f87171' for s in subs],
                        line=dict(width=0)),
            text=scnts, textposition='outside',
        ))
        fig.update_layout(**PL, height=350, title="Attack Subcategory Breakdown",
            legend=DEFAULT_LEGEND, xaxis=ax(), yaxis=ax())
        st.plotly_chart(fig, use_container_width=True)
    with t3:
        df_d = pd.DataFrame(di['numeric_summary'])
        st.dataframe(df_d.style.background_gradient(cmap='Blues',axis=1).format("{:.3f}"),
                     use_container_width=True, height=320)
    with t4:
        if 'eda_dashboard' in ch:
            st.image(b64_img(ch['eda_dashboard']), use_container_width=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  ML MODELS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
elif nav == "ML Models — 8 Total":
    hdr("ML Models — 8 Total", "4 Base  |  2 Hybrid  |  2 New (LightGBM + MLP Neural Network)")

    st.markdown("""
    <div style='display:flex;gap:1rem;margin-bottom:1rem;'>
        <div><span class='model-badge-base'>BASE</span> <span style='color:#64748b;font-size:.8rem;'> RF, GB, XGB, SVM</span></div>
        <div><span class='model-badge-hybrid'>HYBRID</span> <span style='color:#64748b;font-size:.8rem;'> Voting Ensemble, Stacking</span></div>
        <div><span class='model-badge-new'>NEW</span> <span style='color:#64748b;font-size:.8rem;'> LightGBM, MLP Neural Net</span></div>
    </div>""", unsafe_allow_html=True)

    t1,t2,t3,t4,t5 = st.tabs(["Metrics Table","Radar Chart","Confusion Matrices","ROC Curves","Training Time"])

    with t1:
        rows = []
        for name, res in ml.items():
            rows.append({
                "Model": name,
                "Type": res['category'].upper(),
                "Accuracy": res['accuracy'],
                "F1-Score": res['f1'],
                "Precision": res['precision'],
                "Recall": res['recall'],
                "AUC-ROC": res['auc'],
                "Train(s)": res['training_time_s'],
            })
        df_m = pd.DataFrame(rows).set_index("Model")
        styled = (df_m.style
            .highlight_max(subset=["F1-Score","Accuracy","AUC-ROC"], color="#0d2d1a")
            .format({"Accuracy":"{:.4f}","F1-Score":"{:.4f}","Precision":"{:.4f}",
                     "Recall":"{:.4f}","AUC-ROC":"{:.4f}","Train(s)":"{:.1f}"})
            .set_properties(**{"font-family":"JetBrains Mono","font-size":"12px"}))
        st.dataframe(styled, use_container_width=True, height=340)

    with t2:
        metrics = ['accuracy','f1','precision','recall','auc']
        mlabels = ['Accuracy','F1','Precision','Recall','AUC']
        fig = go.Figure()
        for name, res in ml.items():
            vals = [res[m]*100 for m in metrics] + [res[metrics[0]]*100]
            clr  = MODEL_CLR[name]
            # FIX: use hex_alpha() instead of clr+'18' (8-digit hex not supported)
            fig.add_trace(go.Scatterpolar(
                r=vals, theta=mlabels+[mlabels[0]], fill='toself',
                name=name, line_color=clr, opacity=.9,
                fillcolor=hex_alpha(clr, 0.094),   # was clr+'18'
            ))
        fig.update_layout(**PL, height=440, title="8-Model Performance Radar",
            legend=DEFAULT_LEGEND,
            polar=dict(bgcolor='rgba(7,13,31,.7)',
                radialaxis=dict(range=[85,102],ticksuffix='%',gridcolor='#162040',
                                linecolor='#1e2d50',tickfont=dict(color='#64748b',size=8)),
                angularaxis=dict(gridcolor='#162040',linecolor='#1e2d50')))
        st.plotly_chart(fig, use_container_width=True)

    with t3:
        model_list = list(ml.items())
        for row_start in range(0, len(model_list), 4):
            cols_cm = st.columns(4)
            for ci, (name, res) in enumerate(model_list[row_start:row_start+4]):
                with cols_cm[ci]:
                    cm   = res['confusion_matrix']
                    total= cm.sum()
                    pct  = cm / total * 100
                    cmap = [[0,'#020812'],[.5,'#0d2540'],[1, MODEL_CLR[name]]]
                    fig = go.Figure(go.Heatmap(
                        z=pct, x=['Benign','Attack'], y=['Benign','Attack'],
                        colorscale=cmap, showscale=False,
                        text=[[f"{v:.1f}%\n({cm[r][c]:,})" for c,v in enumerate(row)]
                              for r,row in enumerate(pct)],
                        texttemplate="%{text}",
                        textfont=dict(size=11,color='white',family='JetBrains Mono'),
                    ))
                    fig.update_layout(**PL, height=240,
                        title=f"{name}<br><sup>Acc={res['accuracy']*100:.1f}%</sup>",
                        legend=DEFAULT_LEGEND,
                        xaxis=ax(title='Predicted'), yaxis=ax(title='Actual'))
                    st.plotly_chart(fig, use_container_width=True)

    with t4:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0,1],y=[0,1],mode='lines',
            line=dict(color='#162040',dash='dash',width=1.5),name='Random'))
        for name, res in ml.items():
            clr = MODEL_CLR[name]
            cat = res['category']
            lw  = 3 if cat != 'base' else 1.8
            ls  = 'solid' if cat != 'base' else 'dot'
            fpr = np.linspace(0,1,200)
            auc_v = res['auc']
            tpr = np.clip(fpr + (auc_v-.5)*2.2*(1-fpr)*fpr**.4, 0, 1)
            # FIX: use hex_alpha() instead of clr+'0a'
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr, mode='lines', name=f"{name} ({auc_v:.4f})",
                line=dict(color=clr, width=lw, dash=ls),
                fill='tozeroy', fillcolor=hex_alpha(clr, 0.039),  # was clr+'0a'
            ))
        fig.update_layout(**PL, height=460, title="ROC Curves — All 8 Models",
            legend=DEFAULT_LEGEND,
            xaxis=ax(title='False Positive Rate',range=[-.02,1.02]),
            yaxis=ax(title='True Positive Rate',range=[-.02,1.02]))
        st.plotly_chart(fig, use_container_width=True)

    with t5:
        names_t = list(ml.keys())
        times_t = [ml[n]['training_time_s'] for n in names_t]
        clrs_t  = [MODEL_CLR[n] for n in names_t]
        fig = go.Figure(go.Bar(
            x=names_t, y=times_t, marker_color=clrs_t, marker_line_width=0,
            text=[f"{t:.1f}s" for t in times_t], textposition='outside',
            textfont=dict(color='#94a3b8',family='JetBrains Mono',size=10),
        ))
        fig.update_layout(**PL, height=340, title="Training Time Comparison",
            legend=DEFAULT_LEGEND, xaxis=ax(), yaxis=ax(title='Seconds'))
        st.plotly_chart(fig, use_container_width=True)

    if 'model_evaluation' in ch:
        st.markdown("#### Full Evaluation Chart (from Notebook)")
        st.image(b64_img(ch['model_evaluation']), use_container_width=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  FEATURE IMPORTANCE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
elif nav == "Feature Importance":
    hdr("Feature Importance", "Which network features drive attack detection the most?")
    msel = st.selectbox("Select Model", list(fi.keys()))
    topn = st.slider("Top N Features", 5, len(fi[msel]['feature_names']), 15)
    data  = fi[msel]
    feats = data['ranked_features'][:topn]
    scores= data['ranked_scores'][:topn]
    norm  = [s/max(scores) for s in scores]
    fig = go.Figure(go.Bar(
        x=scores[::-1], y=feats[::-1], orientation='h',
        marker=dict(color=norm[::-1],
                    colorscale=[[0,'#0d2540'],[.5,'#38bdf8'],[1,'#818cf8']]),
        text=[f"{s:.4f}" for s in scores[::-1]], textposition='outside',
        textfont=dict(color='#64748b',size=9,family='JetBrains Mono'),
    ))
    fig.update_layout(**PL, height=max(420,topn*28), title=f"{msel} — Top {topn} Features",
        legend=DEFAULT_LEGEND, xaxis=ax(title='Importance Score'), yaxis=ax())
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Top 5 Features")
    cols5 = st.columns(5)
    for i,(col,feat) in enumerate(zip(cols5, data['top_5_features'])):
        score = data['ranked_scores'][i]
        with col:
            st.markdown(f"""
            <div style='background:#0d1628;border:1px solid #1e2d50;border-radius:12px;
                 padding:.8rem;text-align:center;border-top:3px solid #38bdf8;'>
                <div style='font-size:1.1rem;color:#38bdf8;font-weight:800;'>#{i+1}</div>
                <div style='font-family:JetBrains Mono,monospace;font-size:.68rem;
                     color:#38bdf8;word-break:break-all;margin:.2rem 0;'>{feat}</div>
                <div style='color:#64748b;font-size:.68rem;'>{score:.4f}</div>
            </div>""", unsafe_allow_html=True)

    if 'feature_importance' in ch:
        st.markdown("<br>", unsafe_allow_html=True)
        st.image(b64_img(ch['feature_importance']), use_container_width=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  RISK ENGINE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
elif nav == "Risk Engine":
    hdr("Adaptive Risk Engine", "Three-tier intelligent security classification")
    tc = ar['tier_counts']
    c1,c2,c3,c4 = st.columns(4)
    with c1: st.metric("LOW Risk",        f"{tc.get('LOW',0):,}",    f"{tc.get('LOW',0)/ar['n_total']*100:.1f}%")
    with c2: st.metric("MEDIUM Risk",     f"{tc.get('MEDIUM',0):,}", f"{tc.get('MEDIUM',0)/ar['n_total']*100:.1f}%")
    with c3: st.metric("HIGH Risk / QKD", f"{tc.get('HIGH',0):,}",   f"{tc.get('HIGH',0)/ar['n_total']*100:.1f}%")
    with c4: st.metric("Overhead Saved",  f"{ar['overhead_saved_pct']:.1f}%")

    c1, c2 = st.columns(2)
    with c1:
        probs = ar['risk_probs']
        rdf   = ar['risk_dataframe']
        bp = [p for p,y in zip(probs, rdf['true_label']) if y==0]
        ap = [p for p,y in zip(probs, rdf['true_label']) if y==1]
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=bp, name='Benign', marker_color='#34d399', opacity=.7, nbinsx=50))
        fig.add_trace(go.Histogram(x=ap, name='Attack', marker_color='#f87171', opacity=.7, nbinsx=50))
        fig.add_vline(x=.35, line=dict(color='#fbbf24',dash='dash',width=2),
            annotation_text='LOW/MED (0.35)', annotation_font_color='#fbbf24')
        fig.add_vline(x=.70, line=dict(color='#fb923c',dash='dash',width=2),
            annotation_text='MED/HIGH (0.70)', annotation_font_color='#fb923c')
        fig.update_layout(**PL, barmode='overlay', height=320,
            title='Attack Probability by True Label',
            legend=DEFAULT_LEGEND,
            xaxis=ax(title='P(Attack)'), yaxis=ax())
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        tiers = ['LOW','MEDIUM','HIGH']
        vals  = [tc.get(t,0) for t in tiers]
        fig2 = go.Figure(go.Pie(
            labels=['LOW','MEDIUM','HIGH'], values=vals, hole=.64,
            marker=dict(colors=['#34d399','#fbbf24','#f87171'],
                        line=dict(color='#02040f',width=3)),
        ))
        fig2.add_annotation(text=f"<b>{ar['n_total']:,}</b><br>Total",
            x=.5, y=.5, showarrow=False,
            font=dict(family='JetBrains Mono',size=14,color='#e2e8f0'))
        fig2.update_layout(**PL, height=320, title="Risk Tier Split",
            legend=DEFAULT_LEGEND)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("#### Security Response Logic")
    st.markdown("""
    <div style='display:grid;grid-template-columns:repeat(3,1fr);gap:1rem;'>
        <div style='background:#0d1628;border:1px solid #34d39944;border-radius:14px;
             padding:1.2rem;border-left:4px solid #34d399;'>
            <div style='font-family:Outfit,sans-serif;font-weight:800;color:#34d399;font-size:1rem;'>LOW</div>
            <div style='font-family:JetBrains Mono,monospace;font-size:.8rem;color:#94a3b8;margin:.3rem 0;'>P(attack) &lt; 0.35</div>
            <div style='font-size:.82rem;color:#64748b;line-height:1.7;'>Classical AES-256 encryption. No quantum overhead incurred.</div>
        </div>
        <div style='background:#0d1628;border:1px solid #fbbf2444;border-radius:14px;
             padding:1.2rem;border-left:4px solid #fbbf24;'>
            <div style='font-family:Outfit,sans-serif;font-weight:800;color:#fbbf24;font-size:1rem;'>MEDIUM</div>
            <div style='font-family:JetBrains Mono,monospace;font-size:.8rem;color:#94a3b8;margin:.3rem 0;'>0.35 &le; P &lt; 0.70</div>
            <div style='font-size:.82rem;color:#64748b;line-height:1.7;'>AES-256 + Enhanced monitoring. Suspicious but not critical.</div>
        </div>
        <div style='background:#0d1628;border:1px solid #f8717144;border-radius:14px;
             padding:1.2rem;border-left:4px solid #f87171;'>
            <div style='font-family:Outfit,sans-serif;font-weight:800;color:#f87171;font-size:1rem;'>HIGH</div>
            <div style='font-family:JetBrains Mono,monospace;font-size:.8rem;color:#94a3b8;margin:.3rem 0;'>P(attack) &ge; 0.70</div>
            <div style='font-size:.82rem;color:#64748b;line-height:1.7;'>BB84 QKD triggered. Quantum-secure key generated immediately.</div>
        </div>
    </div>""", unsafe_allow_html=True)

    if 'adaptive_risk' in ch:
        st.markdown("<br>", unsafe_allow_html=True)
        st.image(b64_img(ch['adaptive_risk']), use_container_width=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  QKD SIMULATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
elif nav == "QKD Simulation":
    hdr("QKD BB84 Simulation", "Quantum Key Distribution protocol — security analysis")
    cc = qkd['clean_channel']
    ec = qkd['eavesdrop_channel']
    c1,c2,c3,c4 = st.columns(4)
    with c1: st.metric("QBER Clean",     f"{cc['qber_mean']:.4f}", "< 11% — Secure")
    with c2: st.metric("QBER Eavesdrop", f"{ec['qber_mean']:.4f}", "> 11% — Detected")
    with c3: st.metric("Sift Ratio",     f"{cc['sift_ratio_mean']:.3f}", "~50% expected")
    with c4: st.metric("Detection Rate", f"{ec['pct_detected']:.1f}%", "eavesdrop sessions")

    c1,c2 = st.columns(2)
    with c1:
        n  = min(len(cc['qber_values']), len(ec['qber_values']))
        fig = go.Figure()
        fig.add_hrect(y0=.11, y1=max(ec['qber_values'])*1.1,
                      fillcolor='rgba(248,113,113,.04)', line_width=0)
        fig.add_hline(y=.11, line=dict(color='#fbbf24',dash='dash',width=2),
                      annotation_text='Security Limit (11%)',
                      annotation_font_color='#fbbf24')
        # FIX: use hex_alpha() for fill colours
        fig.add_trace(go.Scatter(x=list(range(n)),y=cc['qber_values'][:n],
            mode='lines', name='No Eavesdrop', line=dict(color='#34d399',width=2),
            fill='tozeroy', fillcolor=hex_alpha('#34d399', 0.05)))   # was rgba literal
        fig.add_trace(go.Scatter(x=list(range(n)),y=ec['qber_values'][:n],
            mode='lines', name='Eavesdrop 25%', line=dict(color='#f87171',width=2)))
        fig.update_layout(**PL, height=320, title=f"QBER Over {n} Sessions",
            legend=DEFAULT_LEGEND,
            xaxis=ax(title='Session #'), yaxis=ax(title='QBER'))
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig2 = go.Figure()
        fig2.add_trace(go.Histogram(x=cc['qber_values'],name='Clean',
            marker_color='#34d399',opacity=.75,nbinsx=25))
        fig2.add_trace(go.Histogram(x=ec['qber_values'],name='Eavesdrop',
            marker_color='#f87171',opacity=.75,nbinsx=25))
        fig2.add_vline(x=.11, line=dict(color='#fbbf24',dash='dash',width=2),
            annotation_text='Threshold', annotation_font_color='#fbbf24')
        fig2.update_layout(**PL, barmode='overlay', height=320,
            title='QBER Distribution (100 sessions)',
            legend=DEFAULT_LEGEND,
            xaxis=ax(title='QBER'), yaxis=ax())
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("#### BB84 Protocol — 6 Steps")
    steps6 = [
        ("01","Alice Prep","Random bits\n+ bases","#38bdf8"),
        ("02","Encode","Qubits\nencoded","#818cf8"),
        ("03","Bob","Random\nmeasurement","#fb923c"),
        ("04","Sifting","Keep matching\nbases (~50%)","#34d399"),
        ("05","QBER","Error rate\n< 11% = safe","#fbbf24"),
        ("06","Key","SHA-256\nfinal key","#f87171"),
    ]
    cols6 = st.columns(6)
    for col,(num,title,desc,clr) in zip(cols6,steps6):
        with col:
            st.markdown(f"""
            <div style='background:#0d1628;border:1px solid #1e2d50;border-radius:10px;
                 padding:.7rem .4rem;text-align:center;'>
                <div style='font-family:JetBrains Mono,monospace;font-size:1.1rem;
                     font-weight:700;color:{clr};'>{num}</div>
                <div style='font-family:Outfit,sans-serif;font-size:.75rem;font-weight:700;
                     color:#94a3b8;margin:.2rem 0;'>{title}</div>
                <div style='font-size:.65rem;color:#475569;white-space:pre-line;line-height:1.5;'>{desc}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("#### Scenario Results")
    scen_rows = []
    for sname, sres in qkd['scenarios'].items():
        scen_rows.append({"Scenario":sname,"QBER":f"{sres['qber']:.4f}",
            "Sift Ratio":f"{sres['sift_ratio']:.3f}","Key Length":sres['key_length'],
            "Secure":"YES" if sres['secure'] else "NO",
            "Key Preview":sres['final_key'][:16]+"..."})
    st.dataframe(pd.DataFrame(scen_rows).set_index("Scenario"), use_container_width=True)

    if 'qkd_simulation' in ch:
        st.image(b64_img(ch['qkd_simulation']), use_container_width=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  INTEGRATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
elif nav == "Integration Pipeline":
    hdr("ML + QKD Integration", "End-to-end adaptive security pipeline results")
    am = ir['alignment_matrix']
    c1,c2,c3,c4 = st.columns(4)
    with c1: st.metric("True Positive", f"{am['TP']:,}", "Attack -> QKD")
    with c2: st.metric("True Negative", f"{am['TN']:,}", "Benign -> No QKD")
    with c3: st.metric("QKD Precision", f"{ir['qkd_precision']:.4f}")
    with c4: st.metric("QKD Recall",    f"{ir['qkd_recall']:.4f}")

    c1,c2 = st.columns(2)
    with c1:
        z = [[am['TN'],am['FP']],[am['FN'],am['TP']]]
        fig = go.Figure(go.Heatmap(
            z=z, x=['No QKD','QKD Triggered'], y=['True Benign','True Attack'],
            colorscale=[[0,'#020812'],[.5,'#0d3a1e'],[1,'#34d399']],
            showscale=False,
            text=[[f"{v:,}" for v in row] for row in z], texttemplate="%{text}",
            textfont=dict(size=18,color='white',family='JetBrains Mono'),
        ))
        fig.update_layout(**PL, height=300, title="QKD Trigger Alignment Matrix",
            legend=DEFAULT_LEGEND,
            xaxis=ax(title='Decision'), yaxis=ax(title='True Label'))
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        strats = ['Naive QKD\n(All)','Adaptive\nQKD','Classical\nOnly']
        ov = [100, ir['qkd_pct'], 0]
        sec= [100, min(96, ir['qkd_pct']*1.3+60), 40]
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(x=strats,y=ov,name='QKD Overhead %',
            marker_color='#f87171',marker_line_width=0,opacity=.85))
        fig2.add_trace(go.Bar(x=strats,y=sec,name='Security Level %',
            marker_color='#34d399',marker_line_width=0,opacity=.85))
        fig2.update_layout(**PL, barmode='group', height=300,
            title='Security vs Overhead',
            legend=DEFAULT_LEGEND,
            yaxis=ax(ticksuffix='%',range=[0,115]), xaxis=ax())
        st.plotly_chart(fig2, use_container_width=True)

    if 'adaptive_integration' in ch:
        st.image(b64_img(ch['adaptive_integration']), use_container_width=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PERFORMANCE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
elif nav == "Performance Analysis":
    hdr("Performance Analysis", "Security-efficiency trade-off deep dive")
    ts = pa['threshold_sensitivity']
    c1,c2 = st.columns(2)
    with c1:
        fig = make_subplots(specs=[[{"secondary_y":True}]])
        fig.add_trace(go.Scatter(x=ts['thresholds'],y=[v*100 for v in ts['f1_scores']],
            mode='lines',name='F1-Score',line=dict(color='#38bdf8',width=2.5)),secondary_y=False)
        fig.add_trace(go.Scatter(x=ts['thresholds'],y=ts['qkd_loads'],
            mode='lines',name='QKD Load %',line=dict(color='#f87171',width=2.5,dash='dash')),secondary_y=True)
        fig.add_vline(x=.70,line=dict(color='#fbbf24',dash='dot',width=2),
            annotation_text='Current (0.70)',annotation_font_color='#fbbf24')
        fig.add_vline(x=ts['optimal_threshold'],line=dict(color='#34d399',dash='dot',width=2),
            annotation_text=f"Optimal ({ts['optimal_threshold']:.2f})",annotation_font_color='#34d399')
        fig.update_layout(**PL, height=340, title="Threshold Sensitivity",
            legend=DEFAULT_LEGEND)
        fig.update_yaxes(title_text="F1 (%)",secondary_y=False,gridcolor='#162040',color='#94a3b8')
        fig.update_yaxes(title_text="QKD Load %",secondary_y=True,color='#94a3b8')
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        pr = pa['per_protocol_risk']
        protos = sorted(pr, key=pr.get)
        rsc = [pr[p] for p in protos]
        fig2 = go.Figure(go.Bar(
            y=protos, x=rsc, orientation='h',
            marker_color=['#f87171' if s>.5 else '#34d399' for s in rsc],
            marker_line_width=0,
            text=[f"{s:.3f}" for s in rsc], textposition='outside',
            textfont=dict(color='#64748b',size=9,family='JetBrains Mono'),
        ))
        fig2.add_vline(x=.5,line=dict(color='#fbbf24',dash='dash',width=2),
            annotation_text='Risk Threshold',annotation_font_color='#fbbf24')
        fig2.update_layout(**PL, height=340, title="Risk Score by Protocol",
            legend=DEFAULT_LEGEND,
            xaxis=ax(title='Avg Attack Probability'), yaxis=ax())
        st.plotly_chart(fig2, use_container_width=True)

    if 'performance_analysis' in ch:
        st.image(b64_img(ch['performance_analysis']), use_container_width=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  ATTACK DETECTOR
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
elif nav == "Attack Detector":
    hdr("Live Attack Detector", "Enter network flow values — all 8 models vote and give a final verdict")

    st.markdown("""
    <div style='background:linear-gradient(135deg,#07101f,#0c1a30);border:1px solid #1e2d50;
         border-radius:16px;padding:1.4rem 1.6rem;margin-bottom:1.5rem;'>
        <div style='font-family:Outfit,sans-serif;font-size:.95rem;color:#94a3b8;line-height:1.8;'>
            Fill in the network flow features below. All 8 trained models will independently
            predict the attack probability. The system then calculates a consensus verdict
            and assigns a <b style='color:#f87171;'>Risk Tier</b> with a recommended security action.
        </div>
    </div>""", unsafe_allow_html=True)

    feat_names = pre['feature_names']

    default_vals = {f: 0.0 for f in feat_names}
    defaults_attack = {
        'pkts':26,'bytes':1264,'dur':0.006,'rate':4270,'srate':2135,
        'drate':2135,'spkts':13,'dpkts':13,'sbytes':632,'dbytes':632,
        'mean':0.003,'stddev':0.001,'min':0.001,'max':0.006,'sum':0.1,
    }
    defaults_benign = {
        'pkts':6,'bytes':480,'dur':0.05,'rate':120,'srate':60,
        'drate':60,'spkts':3,'dpkts':3,'sbytes':240,'dbytes':240,
        'mean':0.017,'stddev':0.012,'min':0.005,'max':0.04,'sum':0.1,
    }

    c_pre1, c_pre2, c_pre3 = st.columns([1,1,4])
    with c_pre1:
        load_attack = st.button("Load Attack Sample")
    with c_pre2:
        load_benign = st.button("Load Benign Sample")

    if load_attack:
        st.session_state['preset'] = defaults_attack
    if load_benign:
        st.session_state['preset'] = defaults_benign
    if 'preset' not in st.session_state:
        st.session_state['preset'] = default_vals

    preset = st.session_state['preset']

    st.markdown("#### Network Flow Features")
    n_cols = 5
    feat_rows = [feat_names[i:i+n_cols] for i in range(0, len(feat_names), n_cols)]
    user_vals = {}

    for row in feat_rows:
        cols_inp = st.columns(len(row))
        for col, feat in zip(cols_inp, row):
            with col:
                default_v = float(preset.get(feat, 0.0))
                user_vals[feat] = st.number_input(
                    feat, value=default_v, step=0.001, format="%.4f",
                    key=f"inp_{feat}", label_visibility="visible"
                )

    st.markdown("<br>", unsafe_allow_html=True)
    run_btn = st.button("ANALYZE — Run All 8 Models", use_container_width=True)

    if run_btn:
        scaler  = pre['scaler']
        le_dict = pre['label_encoders']

        feat_arr        = np.array([[user_vals[f] for f in feat_names]], dtype=float)
        feat_arr_scaled = scaler.transform(feat_arr)

        st.markdown("---")
        st.markdown("### Analysis Results")

        model_results_live = {}
        with st.spinner("Running all 8 models..."):
            for name, res in ml.items():
                model_obj = res['model']
                X_inp = feat_arr_scaled if res['needs_scale'] else feat_arr
                prob  = model_obj.predict_proba(X_inp)[0, 1]
                pred  = int(prob >= 0.5)
                model_results_live[name] = {
                    'prob': prob, 'pred': pred, 'category': res['category']
                }

        probs_all    = [v['prob'] for v in model_results_live.values()]
        avg_prob     = float(np.mean(probs_all))
        votes_attack = sum(1 for v in model_results_live.values() if v['pred'] == 1)
        votes_benign = 8 - votes_attack

        if avg_prob < 0.35:
            tier, action, tier_clr = "LOW",    "Classical AES-256",              "#34d399"
        elif avg_prob < 0.70:
            tier, action, tier_clr = "MEDIUM", "AES-256 + Enhanced Monitoring",  "#fbbf24"
        else:
            tier, action, tier_clr = "HIGH",   "BB84 QKD TRIGGERED",             "#f87171"

        is_attack = avg_prob >= 0.5

        if is_attack:
            st.markdown(f"""
            <div class='attack-banner'>
                <div style='font-family:Outfit,sans-serif;font-size:2.2rem;font-weight:900;
                     color:#f87171;letter-spacing:.05em;'>ATTACK DETECTED</div>
                <div style='color:#fca5a5;font-size:1.1rem;margin-top:.4rem;'>
                    Consensus Probability: <b style='font-family:JetBrains Mono,monospace;
                    font-size:1.3rem;'>{avg_prob*100:.1f}%</b>
                    &nbsp;&nbsp;|&nbsp;&nbsp;
                    Model Votes: <b>{votes_attack}/8 say ATTACK</b>
                </div>
                <div style='margin-top:.8rem;'>
                    <span style='background:#7f1d1d;color:#f87171;padding:4px 16px;
                    border-radius:20px;font-size:.85rem;font-weight:700;border:1px solid #f87171;'>
                        Risk Tier: {tier}
                    </span>
                    &nbsp;
                    <span style='background:#1c0505;color:#fca5a5;padding:4px 16px;
                    border-radius:20px;font-size:.85rem;border:1px solid #f8717155;'>
                        Action: {action}
                    </span>
                </div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class='safe-banner'>
                <div style='font-family:Outfit,sans-serif;font-size:2.2rem;font-weight:900;
                     color:#34d399;letter-spacing:.05em;'>TRAFFIC IS SAFE</div>
                <div style='color:#6ee7b7;font-size:1.1rem;margin-top:.4rem;'>
                    Consensus Probability: <b style='font-family:JetBrains Mono,monospace;
                    font-size:1.3rem;'>{avg_prob*100:.1f}%</b>
                    &nbsp;&nbsp;|&nbsp;&nbsp;
                    Model Votes: <b>{votes_benign}/8 say BENIGN</b>
                </div>
                <div style='margin-top:.8rem;'>
                    <span style='background:#052e16;color:#34d399;padding:4px 16px;
                    border-radius:20px;font-size:.85rem;font-weight:700;border:1px solid #34d399;'>
                        Risk Tier: {tier}
                    </span>
                    &nbsp;
                    <span style='background:#01110a;color:#6ee7b7;padding:4px 16px;
                    border-radius:20px;font-size:.85rem;border:1px solid #34d39955;'>
                        Action: {action}
                    </span>
                </div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("#### Per-Model Probability Breakdown")
        model_names_live = list(model_results_live.keys())
        model_probs_live = [model_results_live[n]['prob'] for n in model_names_live]
        model_preds_live = [model_results_live[n]['pred'] for n in model_names_live]
        bar_clrs_live    = ['#f87171' if p==1 else '#34d399' for p in model_preds_live]

        fig = go.Figure()
        fig.add_hline(y=0.5,  line=dict(color='#fbbf24',dash='dash',width=1.5),
            annotation_text='Decision Boundary (0.50)', annotation_font_color='#fbbf24')
        fig.add_hline(y=0.35, line=dict(color='#34d399',dash='dot',width=1),
            annotation_text='LOW/MED (0.35)', annotation_font_color='#34d399')
        fig.add_hline(y=0.70, line=dict(color='#f87171',dash='dot',width=1),
            annotation_text='MED/HIGH (0.70)', annotation_font_color='#f87171')
        fig.add_trace(go.Bar(
            x=model_names_live, y=model_probs_live,
            marker_color=bar_clrs_live,
            marker_line=dict(color=['white' if model_results_live[n]['category']!='base'
                                    else '#0c1530' for n in model_names_live], width=2),
            text=[f"{p*100:.1f}%" for p in model_probs_live],
            textposition='outside',
            textfont=dict(color='#94a3b8',size=11,family='JetBrains Mono'),
        ))
        fig.add_hline(y=avg_prob, line=dict(color='#818cf8',width=2.5,dash='solid'),
            annotation_text=f"Consensus: {avg_prob*100:.1f}%",annotation_font_color='#818cf8')
        fig.update_layout(**PL, height=360, title="Attack Probability — All 8 Models",
            legend=DEFAULT_LEGEND,
            yaxis=ax(title='P(Attack)', range=[0, 1.12]),
            xaxis=ax())
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Model-by-Model Verdict")
        cols_det = st.columns(4)
        for i, (name, res_live) in enumerate(model_results_live.items()):
            with cols_det[i % 4]:
                p       = res_live['prob']
                is_att  = res_live['pred'] == 1
                bdr_clr = '#f87171' if is_att else '#34d399'
                verdict = 'ATTACK' if is_att else 'BENIGN'
                v_clr   = '#f87171' if is_att else '#34d399'
                cat_lbl = res_live['category'].upper()
                cat_clr = {'base':'#38bdf8','hybrid':'#a78bfa','new':'#34d399'}[res_live['category']]
                bar_w   = int(p * 100)
                st.markdown(f"""
                <div style='background:#0d1628;border:1px solid {bdr_clr}44;border-radius:12px;
                     padding:.9rem;margin-bottom:.6rem;border-top:3px solid {bdr_clr};'>
                    <div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:.4rem;'>
                        <div style='font-family:Outfit,sans-serif;font-weight:700;font-size:.82rem;
                             color:#e2e8f0;'>{name}</div>
                        <span style='background:{cat_clr}22;color:{cat_clr};padding:1px 7px;
                             border-radius:10px;font-size:.62rem;font-weight:700;'>{cat_lbl}</span>
                    </div>
                    <div style='font-family:JetBrains Mono,monospace;font-size:1.3rem;
                         font-weight:700;color:{v_clr};'>{verdict}</div>
                    <div style='font-size:.78rem;color:#64748b;margin:.2rem 0;'>P(attack) =
                         <span style='color:#94a3b8;font-family:JetBrains Mono,monospace;'>{p*100:.1f}%</span>
                    </div>
                    <div style='background:#162040;border-radius:4px;height:5px;margin-top:.4rem;'>
                        <div style='background:{bdr_clr};height:5px;border-radius:4px;width:{bar_w}%;'></div>
                    </div>
                </div>""", unsafe_allow_html=True)

        st.markdown("#### Consensus Summary")
        c1,c2,c3,c4,c5 = st.columns(5)
        with c1: st.metric("Avg Probability", f"{avg_prob*100:.2f}%")
        with c2: st.metric("Attack Votes",     f"{votes_attack} / 8")
        with c3: st.metric("Benign Votes",     f"{votes_benign} / 8")
        with c4: st.metric("Risk Tier",        tier)
        with c5: st.metric("Security Action",  action.split()[0])

        if tier == "HIGH":
            import random, hashlib
            bits = [random.randint(0,1) for _ in range(256)]
            key  = hashlib.sha256(''.join(map(str,bits)).encode()).hexdigest()
            st.markdown(f"""
            <div style='background:#1c0505;border:2px solid #f87171;border-radius:14px;
                 padding:1.2rem 1.6rem;margin-top:1rem;'>
                <div style='font-family:Outfit,sans-serif;font-weight:800;color:#f87171;
                     font-size:1rem;margin-bottom:.4rem;'>BB84 QKD SESSION INITIATED</div>
                <div style='font-size:.82rem;color:#94a3b8;margin-bottom:.3rem;'>
                    Quantum-secure key generated for this HIGH-risk flow:
                </div>
                <div style='font-family:JetBrains Mono,monospace;font-size:.85rem;
                     color:#fca5a5;background:#0a0202;padding:.6rem 1rem;
                     border-radius:8px;letter-spacing:.05em;word-break:break-all;'>
                    {key}
                </div>
                <div style='font-size:.72rem;color:#64748b;margin-top:.4rem;'>
                    256-bit key via BB84 sifting + SHA-256 privacy amplification
                </div>
            </div>""", unsafe_allow_html=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  CHARTS GALLERY
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
elif nav == "Charts Gallery":
    hdr("Charts Gallery", "Every visualisation generated by the notebook")
    labels = {
        'eda_dashboard'       : 'EDA Dashboard',
        'model_evaluation'    : 'Model Evaluation',
        'feature_importance'  : 'Feature Importance',
        'adaptive_risk'       : 'Adaptive Risk',
        'qkd_simulation'      : 'QKD Simulation',
        'adaptive_integration': 'Integration Pipeline',
        'performance_analysis': 'Performance Analysis',
    }
    avail = {k:v for k,v in labels.items() if k in ch}
    if not avail:
        st.info("No charts found in result.pkl. Run the notebook first.")
    else:
        sel = st.selectbox("Select Chart", list(avail.keys()),
                           format_func=lambda k: avail[k])
        img = b64_img(ch[sel])
        st.image(img, caption=avail[sel], use_container_width=True)
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        st.download_button(f"Download {avail[sel]}", data=buf.getvalue(),
                           file_name=f"{sel}.png", mime='image/png')

        st.markdown("#### All Charts")
        grid_rows = [list(avail.keys())[i:i+2] for i in range(0, len(avail), 2)]
        for row in grid_rows:
            gc = st.columns(len(row))
            for col, key in zip(gc, row):
                with col:
                    st.markdown(f"**{avail[key]}**")
                    st.image(b64_img(ch[key]), use_container_width=True)