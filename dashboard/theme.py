"""Aurora-Sky theme: navy / sky blue / white, glass + bento cards, right-hand control deck, CSS-only animation."""
import datetime as _dt
import streamlit as st

TEAM = [
    {"name": "Naeem Ul Rehman", "short": "Naeem", "roll": "23F-0690", "role": "Cleaning · Features · src/ pipeline", "tag": "N"},
    {"name": "Ubaid Ullah", "short": "Ubaid", "roll": "23F-0704", "role": "EDA · Modeling · Dashboard", "tag": "U"},
]
PHASES = [("01", "Clean", "N"), ("02", "Explore", "U"), ("03", "Engineer", "N"), ("04", "Model", "U"), ("05", "Evaluate", "N+U"), ("06", "Document", "N+U")]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500;600&display=swap');
@property --a{syntax:'<angle>';initial-value:0deg;inherits:false}
:root{--navy:#0A1F44;--navy2:#12336B;--blue:#1E6FD9;--sky:#6EC6FF;--sky2:#CFEBFF;--ice:#F3F9FF;--ink:#0A1F44;--mute:#53708F}
html,body,.stApp,[data-testid="stAppViewContainer"]{font-family:'Inter',system-ui,sans-serif;color:var(--ink)}
h1,h2,h3,h4{font-family:'Space Grotesk','Inter',sans-serif!important;color:var(--navy)!important;letter-spacing:-.3px}
.stApp{background:radial-gradient(1200px 500px at 85% -10%,#BFE6FF 0%,transparent 60%),radial-gradient(900px 500px at -10% 110%,#DDF1FF 0%,transparent 60%),#F7FBFF}
.stApp:before{content:"";position:fixed;inset:0;z-index:0;pointer-events:none;opacity:.5;
 background-image:radial-gradient(#9CCBF2 1px,transparent 1.2px);background-size:26px 26px;
 -webkit-mask-image:linear-gradient(180deg,#000,transparent 70%);mask-image:linear-gradient(180deg,#000,transparent 70%)}
/* ---- orientation: control deck on the RIGHT ---- */
[data-testid="stAppViewContainer"]{flex-direction:row-reverse}
[data-testid="stHeader"]{background:transparent}
.block-container{position:relative;z-index:1;max-width:1250px;padding-top:1rem;animation:rise .8s ease both}
@keyframes rise{from{opacity:0;transform:translateY(24px)}to{opacity:1;transform:none}}
@keyframes spin{to{--a:360deg}}
@keyframes drift{from{transform:translateX(0)}to{transform:translateX(-50%)}}
@keyframes caret{50%{border-color:transparent}}
@keyframes type{from{width:0}to{width:100%}}
@keyframes grow{from{transform:scaleX(0)}to{transform:scaleX(1)}}
@keyframes bob{0%,100%{transform:translateY(0)}50%{transform:translateY(-6px)}}
@keyframes ping{0%{box-shadow:0 0 0 0 rgba(110,198,255,.8)}100%{box-shadow:0 0 0 12px rgba(110,198,255,0)}}
/* ---- brand bar ---- */
.hc-bar{display:flex;align-items:center;justify-content:space-between;padding:10px 18px;margin-bottom:16px;border-radius:999px;
 background:rgba(255,255,255,.72);backdrop-filter:blur(14px);border:1px solid var(--sky2);box-shadow:0 8px 26px rgba(10,31,68,.08)}
.hc-brand{display:flex;align-items:center;gap:10px;font-family:'Space Grotesk',sans-serif;font-weight:700;color:var(--navy)}
.hc-logo{width:34px;height:34px;border-radius:11px;display:grid;place-items:center;color:#fff;font-size:.8rem;
 background:linear-gradient(135deg,var(--navy),var(--blue));animation:ping 2.4s infinite}
.hc-pills span{display:inline-block;margin-left:8px;padding:4px 12px;border-radius:999px;font-size:.78rem;font-weight:600;
 color:var(--navy);background:var(--sky2);border:1px solid var(--sky);transition:.25s}
.hc-pills span:hover{background:var(--navy);color:#fff;transform:translateY(-2px)}
/* ---- hero ---- */
.hc-hero{display:grid;grid-template-columns:1.35fr 1fr;gap:26px;align-items:center;position:relative;overflow:hidden;
 padding:38px 38px 64px;border-radius:30px;color:#fff;margin-bottom:18px;
 background:radial-gradient(600px 300px at 90% 0%,rgba(110,198,255,.45),transparent 60%),linear-gradient(135deg,#0A1F44 0%,#12336B 60%,#1E6FD9 135%);
 box-shadow:0 24px 60px rgba(10,31,68,.30)}
.hc-hi{display:inline-block;padding:5px 14px;border-radius:999px;background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.28);font-size:.85rem}
.hc-hero h1{color:#fff!important;font-size:2.7rem;line-height:1.05;margin:.7rem 0 .4rem;font-weight:700}
.hc-hero h1 em{font-style:normal;background:linear-gradient(90deg,#fff,var(--sky));-webkit-background-clip:text;background-clip:text;color:transparent}
.hc-type{display:inline-block;overflow:hidden;white-space:nowrap;border-right:3px solid var(--sky);max-width:100%;
 color:var(--sky2);font-size:1.05rem;animation:type 3.2s steps(40) .4s both,caret .8s step-end infinite}
.hc-sub{margin:.9rem 0 0;color:#D6ECFF;max-width:520px;font-size:.98rem;line-height:1.55}
.hc-id{display:flex;flex-direction:column;gap:14px;perspective:900px}
.hc-idcard{display:flex;align-items:center;gap:14px;padding:14px 16px;border-radius:20px;background:rgba(255,255,255,.14);
 border:1px solid rgba(255,255,255,.35);backdrop-filter:blur(10px);transition:transform .35s,background .35s;transform:rotateY(-8deg);animation:bob 5s ease-in-out infinite}
.hc-idcard:nth-child(2){animation-delay:1.4s;transform:rotateY(-8deg) translateX(18px)}
.hc-idcard:hover{transform:rotateY(0) scale(1.04);background:rgba(255,255,255,.24)}
.hc-av{flex:none;width:52px;height:52px;border-radius:16px;display:grid;place-items:center;font:700 1.4rem 'Space Grotesk';color:var(--navy);
 background:linear-gradient(135deg,#fff,var(--sky))}
.hc-idcard b{font-family:'Space Grotesk';font-size:1.05rem}
.hc-idcard i{display:block;font-style:normal;font-size:.8rem;color:var(--sky2)}
.hc-roll{display:inline-block;margin-top:4px;padding:2px 11px;border-radius:8px;background:#fff;color:var(--navy);font-weight:700;font-size:.78rem;letter-spacing:1.2px}
.hc-waves{position:absolute;left:0;bottom:-2px;width:100%;height:56px;overflow:hidden}
.hc-waves svg{width:200%;height:100%;animation:drift 11s linear infinite}
.hc-waves svg+svg{position:absolute;left:0;top:10px;opacity:.5;animation-duration:17s}
/* ---- phase timeline ---- */
.hc-line{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin:6px 0 22px;position:relative}
.hc-line:before{content:"";position:absolute;left:4%;right:4%;top:22px;height:3px;border-radius:3px;transform-origin:left;
 background:linear-gradient(90deg,var(--navy),var(--sky));animation:grow 1.6s ease .3s both}
.hc-step{position:relative;text-align:center;font-size:.8rem;color:var(--mute)}
.hc-step u{text-decoration:none;display:grid;place-items:center;width:44px;height:44px;margin:0 auto 6px;border-radius:50%;
 background:#fff;border:3px solid var(--sky);font:700 .85rem 'Space Grotesk';color:var(--navy);transition:.3s;box-shadow:0 6px 16px rgba(30,111,217,.18)}
.hc-step:hover u{background:var(--navy);color:#fff;transform:translateY(-6px) scale(1.1)}
.hc-step b{display:block;color:var(--navy);font-size:.86rem}
.hc-step small{color:var(--blue);font-weight:600}
/* ---- bento metric cards: spinning gradient border ---- */
[data-testid="stMetric"]{padding:14px 18px;border-radius:20px;border:2px solid transparent;
 background:linear-gradient(#fff,#fff) padding-box,conic-gradient(from var(--a),var(--sky),var(--navy),var(--sky)) border-box;
 animation:spin 7s linear infinite;box-shadow:0 10px 26px rgba(30,111,217,.12);transition:transform .3s}
[data-testid="stMetric"]:hover{transform:translateY(-6px) rotate(-.6deg)}
[data-testid="stMetricLabel"] p{color:var(--mute);font-weight:600;text-transform:uppercase;letter-spacing:.7px;font-size:.72rem}
[data-testid="stMetricValue"]{font-family:'Space Grotesk';color:var(--navy);font-weight:700}
/* ---- section headings ---- */
h2:before{content:"";display:inline-block;width:10px;height:26px;margin-right:12px;vertical-align:-4px;border-radius:6px;background:linear-gradient(var(--sky),var(--navy))}
/* ---- segmented tabs ---- */
[data-baseweb="tab-list"]{gap:6px;padding:6px;border-radius:999px;background:rgba(255,255,255,.8);border:1px solid var(--sky2);width:fit-content;box-shadow:0 6px 18px rgba(10,31,68,.07)}
[data-baseweb="tab"]{border-radius:999px;padding:8px 18px;font-weight:600;transition:.25s}
[data-baseweb="tab"]:hover{background:var(--sky2)}
[aria-selected="true"][data-baseweb="tab"]{background:var(--navy);color:#fff!important;box-shadow:0 6px 16px rgba(10,31,68,.35)}
[data-baseweb="tab-highlight"],[data-baseweb="tab-border"]{display:none}
/* ---- controls ---- */
.stButton>button,.stDownloadButton>button{border:0;border-radius:999px;padding:.5rem 1.4rem;color:#fff;font-weight:600;
 background:linear-gradient(90deg,var(--navy),var(--blue));transition:.25s}
.stButton>button:hover,.stDownloadButton>button:hover{transform:translateY(-3px);box-shadow:0 12px 24px rgba(10,31,68,.3);color:#fff}
[data-testid="stSidebar"]{background:rgba(255,255,255,.78);backdrop-filter:blur(18px);border-left:1px solid var(--sky2);border-radius:28px 0 0 28px;box-shadow:-14px 0 40px rgba(10,31,68,.08)}
[data-testid="stSidebar"] h2:before{height:18px;width:7px;margin-right:8px;vertical-align:-2px}
.hc-deck{padding:14px 16px;margin-bottom:14px;border-radius:18px;color:#fff;background:linear-gradient(135deg,var(--navy),var(--blue));animation:rise .8s ease both}
.hc-deck b{font-family:'Space Grotesk';font-size:1rem}.hc-deck small{display:block;color:var(--sky2);margin-top:3px;line-height:1.5}
[data-testid="stDataFrame"]{border-radius:16px;overflow:hidden;box-shadow:0 8px 22px rgba(10,31,68,.10)}
[data-testid="stImage"] img{border-radius:16px;box-shadow:0 10px 26px rgba(10,31,68,.14);transition:transform .35s}
[data-testid="stImage"] img:hover{transform:scale(1.03)}
[data-testid="stExpander"]{border-radius:16px;border:1px solid var(--sky2);background:rgba(255,255,255,.85)}
.hc-foot{margin:40px 0 6px;padding:18px;text-align:center;border-radius:22px;color:#D6ECFF;font-size:.9rem;
 background:linear-gradient(135deg,var(--navy),var(--navy2))}.hc-foot b{color:#fff}
@media (max-width:900px){.hc-hero{grid-template-columns:1fr}.hc-line{grid-template-columns:repeat(3,1fr)}.hc-line:before{display:none}}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>
"""

_WAVE = ('<svg viewBox="0 0 1200 56" preserveAspectRatio="none"><path fill="#F7FBFF" d="M0 28 C150 56 300 0 450 24 S750 56 900 24 S1050 4 1200 28 V56 H0Z"/>'
         '<path fill="#F7FBFF" d="M600 28 C750 56 900 0 1050 24 S1350 56 1500 24 S1650 4 1800 28 V56 H600Z" opacity="0"/></svg>')


def inject():
    st.markdown(CSS, unsafe_allow_html=True)


def _greeting():
    h = _dt.datetime.now().hour
    return "Good morning" if h < 12 else "Good afternoon" if h < 18 else "Good evening"


def hero():
    a, b = TEAM
    bar = ('<div class="hc-bar"><div class="hc-brand"><div class="hc-logo">HC</div>Home Credit Studio</div>'
           f'<div class="hc-pills"><span>{a["roll"]}</span><span>{b["roll"]}</span><span>Fall 2026</span></div></div>')
    cards = "".join(
        f'<div class="hc-idcard"><div class="hc-av">{m["tag"]}</div><div><b>{m["name"]}</b><i>{m["role"]}</i><span class="hc-roll">{m["roll"]}</span></div></div>'
        for m in TEAM)
    hero_html = (f'<div class="hc-hero"><div><span class="hc-hi">👋 {_greeting()}!</span>'
                 f'<h1>Who will repay? <em>Let the data tell the story.</em></h1>'
                 f'<span class="hc-type">Clean data. Honest models. Clear answers.</span>'
                 f'<p class="hc-sub">We\'re {a["short"]} and {b["short"]}. Load a notebook on the right and we\'ll walk you through the cleaning, charts and model results, one friendly step at a time.</p></div>'
                 f'<div class="hc-id">{cards}</div><div class="hc-waves">{_WAVE}{_WAVE}</div></div>')
    steps = "".join(f'<div class="hc-step"><u>{n}</u><b>{t}</b><small>{o}</small></div>' for n, t, o in PHASES)
    st.markdown(bar + hero_html + f'<div class="hc-line">{steps}</div>', unsafe_allow_html=True)


def sidebar_badge():
    a, b = TEAM
    st.sidebar.markdown(
        f'<div class="hc-deck"><b>🎛️ Control deck</b><small>Pick notebooks, choose a view, tweak display.<br>'
        f'{a["short"]} {a["roll"]} · {b["short"]} {b["roll"]}</small></div>', unsafe_allow_html=True)


def footer():
    a, b = TEAM
    st.markdown(f'<div class="hc-foot">Crafted by <b>{a["name"]} ({a["roll"]})</b> &amp; <b>{b["name"]} ({b["roll"]})</b> · '
                f'Home Credit Default Risk · Data Science, Fall 2026</div>', unsafe_allow_html=True)
