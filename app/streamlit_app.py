from __future__ import annotations
import json
import os
import html
import sqlite3
import time
import streamlit as st
import base64, re
from pathlib import Path
from brain_tumor_ai.services.auth import init_db, register, authenticate, create_session, validate_session, revoke_session
from brain_tumor_ai.services.store import add_message, recent_history, add_analysis, add_chat_message, chat_history, list_conversations, create_conversation, dashboard_metrics
from brain_tumor_ai.services.models import inventory, tcga_inference_status
from brain_tumor_ai.services.mri_dataset_testing_ui import render_mri_dataset_testing
from brain_tumor_ai.services.patient_records_ui import render_patient_upload
from brain_tumor_ai.services.classification_report_ui import render_classification_report

st.set_page_config(page_title="BRAIN COUNCIL AI", page_icon="🧠", layout="wide", initial_sidebar_state="collapsed")

STATIC = Path(__file__).parent / "static"
LOGO = STATIC / "brain-council-ai-logo.png"

def data_uri(chemin):
    return "data:image/png;base64," + base64.b64encode(chemin.read_bytes()).decode()

# Remplacement du chemin du logo uniquement. Les couleurs sont gérées par une
# seule charte graphique commune, sans recoloration automatique des contenus.
def habiller(texte):
    if LOGO.exists():
        texte = texte.replace("/app/static/brain-council-ai-logo.png", data_uri(LOGO))
    return texte

THEME_CSS = """
<style>
:root {
    --background: #FFFFFF;
    --sidebar: #F5EFE6;
    --primary: #0594D0;
    --primary-dark: #007198;
    --text: #263746;
    --surface: #FFFFFF;
    --blue-light: #9AC8EB;
}

/* Fond général */
.stApp {
    background: #FFFFFF !important;
    color: #263746 !important;
}

/* Réduire l'espace supérieur */
.block-container {
    max-width: 1500px !important;
    padding-top: 1.5rem !important;
    padding-bottom: 2rem !important;
}

/* Barre latérale beige */
[data-testid="stSidebar"] {
    background: #F5EFE6 !important;
    border-right: 1px solid #E8DED0;
}

[data-testid="stSidebar"] * {
    color: #263746 !important;
}

/* Barre supérieure */
header[data-testid="stHeader"] {
    background: #FFFFFF !important;
}

/* Titres et textes */
h1, h2, h3, h4, p, label,
.stMarkdown, [data-testid="stMetricLabel"] {
    color: #263746 !important;
}

/* Cartes */
[data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stMetric"],
.st-key-profile_panel {
    background: #FFFFFF !important;
    border: 1px solid #E5E9ED !important;
    border-radius: 16px !important;
    box-shadow: 0 3px 12px rgba(38,55,70,0.06);
    padding: 12px;
}

/* Carte Bonjour */
.dash-intro {
    background: #FFFFFF !important;
    border: 1px solid #9AC8EB !important;
    border-radius: 22px !important;
    padding: 28px 32px !important;
    margin-top: 0 !important;
    margin-bottom: 24px !important;
    box-shadow: 0 4px 16px rgba(38,55,70,0.05);
}

.dash-intro h1 {
    color: #263746 !important;
    margin-top: 0 !important;
}

.dash-intro p {
    color: #263746 !important;
}

/* Espacement entre les cartes */
[data-testid="stHorizontalBlock"] {
    gap: 16px !important;
}

/* Boutons */
.stButton > button,
.stFormSubmitButton > button,
[data-testid="stDownloadButton"] > button {
    background: #0594D0 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    min-height: 42px;
    transition: 0.2s ease;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover,
[data-testid="stDownloadButton"] > button:hover {
    background: #007198 !important;
    color: #FFFFFF !important;
    transform: translateY(-1px);
}

/* Champs de saisie */
.stTextInput input,
.stTextArea textarea,
[data-baseweb="select"] > div {
    background: #FFFFFF !important;
    color: #263746 !important;
    border: 1px solid #9AC8EB !important;
    border-radius: 9px !important;
}

/* Page Assistant */
.assistant-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 10px 0 24px;
}

.assistant-title {
    font-size: 34px;
    font-weight: 700;
    color: #263746;
}

.assistant-title span {
    color: #0594D0;
}

.assistant-subtitle {
    font-size: 17px;
    color: #263746;
    margin-top: 6px;
}

.assistant-orb {
    width: 65px;
    height: 65px;
    border-radius: 50%;
    background: radial-gradient(circle at 35% 30%, #9AC8EB, #0594D0 60%, #007198);
    box-shadow: 0 8px 25px rgba(5,148,208,.22);
}

.assistant-panel {
    background: #FFFFFF;
    border: 1px solid #E8EDF1;
    border-radius: 18px;
    padding: 20px;
    box-shadow: 0 5px 20px rgba(38,55,70,.05);
    margin-bottom: 28px;
}

/* Historique assistant */
.chat-history-card {
    background: #FFFFFF;
    border: 1px solid #E5E9ED;
    border-radius: 14px;
    padding: 18px;
    min-height: 115px;
    box-shadow: 0 3px 10px rgba(38,55,70,.04);
}

/* Page Analyse */
.analysis-topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 8px 0 20px;
    border-bottom: 1px solid #E5E9ED;
    margin-bottom: 25px;
}

.analysis-card {
    background: #FFFFFF;
    border: 1px solid #E5E9ED;
    border-radius: 14px;
    padding: 20px;
    box-shadow: 0 3px 12px rgba(38,55,70,.05);
    min-height: 125px;
}

.analysis-card h3 {
    font-size: 14px;
    font-weight: 500;
    margin-bottom: 12px;
}

.analysis-card .number {
    font-size: 29px;
    font-weight: 700;
    color: #263746;
}

.upload-panel {
    background: #FFFFFF;
    border: 1px solid #E5E9ED;
    border-radius: 16px;
    padding: 24px;
    box-shadow: 0 3px 12px rgba(38,55,70,.05);
}

.quick-step {
    background: #FFFFFF;
    border: 1px solid #E5E9ED;
    border-radius: 12px;
    padding: 16px;
}

/* Authentification */
.st-key-auth_card {
    background: #FFFFFF !important;
    border: 1px solid #9AC8EB !important;
    border-radius: 18px !important;
}

.st-key-auth_side {
    background: #007198 !important;
    border-radius: 14px;
}

.st-key-auth_side h2,
.st-key-auth_side p {
    color: #FFFFFF !important;
}

/* Liens */
a {
    color: #007198 !important;
}


/* =========================
   ASSISTANT CHAT
========================= */

.assistant-header {
    margin-bottom: 28px;
}

.assistant-title span {
    color: #007198 !important;
}

/* Messages */
[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
    margin: 14px 0 !important;
}

/* Utilisateur à droite */
[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-user"]
) {
    flex-direction: row-reverse !important;
}

[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-user"]
) [data-testid="stChatMessageContent"] {
    background: #007198 !important;
    border-radius: 18px 18px 4px 18px !important;
    padding: 12px 18px !important;
    margin-left: auto !important;
    max-width: 75% !important;
    width: fit-content !important;
}

[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-user"]
) [data-testid="stChatMessageContent"] p {
    color: #FFFFFF !important;
}

/* Assistant à gauche */
[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-assistant"]
) [data-testid="stChatMessageContent"] {
    background: #F2F7F9 !important;
    border: 1px solid #DCE9EE !important;
    border-radius: 18px 18px 18px 4px !important;
    padding: 12px 18px !important;
    margin-right: auto !important;
    max-width: 85% !important;
    width: fit-content !important;
}

/* Zone de saisie */
.st-key-assistant_question textarea {
    border: none !important;
    box-shadow: none !important;
    background: transparent !important;
    resize: none !important;
}

/* Bouton d'envoi */
.st-key-assistant_send button {
    background: #007198 !important;
    color: white !important;
    border-radius: 10px !important;
    min-height: 42px !important;
}

/* Animation ... */
.typing-indicator {
    display: flex;
    gap: 6px;
    align-items: center;
    background: #F2F7F9;
    border: 1px solid #DCE9EE;
    border-radius: 18px;
    padding: 14px 18px;
    width: fit-content;
}

.typing-indicator span {
    width: 8px;
    height: 8px;
    background: #007198;
    border-radius: 50%;
    animation: typing 1s infinite ease-in-out;
}

.typing-indicator span:nth-child(2) {
    animation-delay: .2s;
}

.typing-indicator span:nth-child(3) {
    animation-delay: .4s;
}

@keyframes typing {
    0%, 60%, 100% {
        opacity: .3;
        transform: translateY(0);
    }
    30% {
        opacity: 1;
        transform: translateY(-5px);
    }
}

/* Responsive */
@media(max-width: 760px) {
    .block-container {
        padding: 1rem !important;
    }

    .assistant-title {
        font-size: 25px;
    }

    .assistant-orb {
        width: 45px;
        height: 45px;
    }

    [data-testid="stChatMessageContent"] {
        max-width: 90% !important;
    }
}

/* HEADER */
.assistant-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 10px 0 30px;
}

.assistant-title {
    font-size: 36px;
    font-weight: 650;
    letter-spacing: -1.5px;
}

.assistant-title span {
    background: linear-gradient(90deg, #007198, #65C8E5);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.assistant-subtitle {
    font-size: 27px;
    color: #171717;
    margin-top: 5px;
}

/* SPHERE */
.assistant-orb {
    width: 70px;
    height: 70px;
    border-radius: 50%;
    background: radial-gradient(
        circle at 35% 25%,
        #74FFFF,
        #00D6D6 45%,
        #007198 85%
    );
    box-shadow: 0 12px 22px #00719835;
}

/* CHAT INPUT */
[data-testid="stChatInput"] {
    background: #FFFFFF !important;
    border: 1px solid #E8EDF1 !important;
    border-radius: 18px !important;
    box-shadow: 0 5px 22px #2637460D !important;
    padding: 14px !important;
    min-height: 170px !important;
}

[data-testid="stChatInput"] textarea {
    background: #FFFFFF !important;
    color: #263746 !important;
    border: none !important;
    box-shadow: none !important;
    font-size: 15px !important;
    min-height: 100px !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #AAB3BA !important;
}

/* BOUTON SEND */
[data-testid="stChatInput"] button {
    background: #0594D0 !important;
    color: #FFFFFF !important;
    border-radius: 9px !important;
}

/* USER MESSAGE */
[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-user"]
) {
    flex-direction: row-reverse !important;
}

[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-user"]
) [data-testid="stChatMessageContent"] {
    background: #007198 !important;
    color: #FFFFFF !important;
    border-radius: 18px 18px 4px 18px !important;
    padding: 12px 18px !important;
    margin-left: auto !important;
}

/* ASSISTANT MESSAGE */
[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-assistant"]
) [data-testid="stChatMessageContent"] {
    background: #F2F7F9 !important;
    border: 1px solid #E1EBEF !important;
    border-radius: 18px 18px 18px 4px !important;
    padding: 12px 18px !important;
}

/* LOADING */
.typing-indicator {
    display: flex;
    gap: 7px;
    padding: 15px;
    background: #F2F7F9;
    border-radius: 15px;
    width: fit-content;
}

.typing-indicator span {
    width: 8px;
    height: 8px;
    background: #007198;
    border-radius: 50%;
    animation: typing 1s infinite ease-in-out;
}

.typing-indicator span:nth-child(2) {
    animation-delay: .2s;
}

.typing-indicator span:nth-child(3) {
    animation-delay: .4s;
}

@keyframes typing {
    0%, 60%, 100% {
        opacity: .3;
        transform: translateY(0);
    }
    30% {
        opacity: 1;
        transform: translateY(-5px);
    }
}

@media(max-width:760px) {
    .assistant-title {
        font-size: 25px;
    }

    .assistant-subtitle {
        font-size: 20px;
    }

    .assistant-orb {
        width: 48px;
        height: 48px;
    }
}
</style>
"""

def appliquer_theme():
    _markdown(THEME_CSS, unsafe_allow_html=True)

if not hasattr(st, "_originaux"):
    st._originaux = (st.markdown, st.iframe)
_markdown, _iframe = st._originaux
st.markdown = lambda corps, *a, **k: _markdown(habiller(corps) if isinstance(corps, str) else corps, *a, **k)
st.iframe = lambda source, *a, **k: _iframe(habiller(source) if isinstance(source, str) else source, *a, **k)

def render_embedded_html(source, height, scrolling=False):
    if "feature-card" in source:
        alt = "Carrousel des fonctionnalités de BRAIN COUNCIL AI"
    elif "projectCarousel" in source:
        alt = "Carrousel scientifique des images et modalités du projet"
    else:
        alt = "Visualisation interactive 3D d'un cerveau anatomique"
    iframe_theme = """
    <style>
    html, body { background: transparent !important; color: #263746 !important; }
    .hero h1, .hero h2, .hero p { color: #263746 !important; }
    .eyebrow { color: #007198 !important; }
    .btn.primary, .primary { background: #0594D0 !important; color: #FFFFFF !important; }
    .btn.secondary, .secondary { background: #007198 !important; color: #FFFFFF !important; }
    .feature-card, .project-card, .card {
        background: #FFFFFF !important; color: #263746 !important;
        border-color: #9AC8EB !important;
    }
    </style>
    """
    if "</style>" in source:
        source = source.replace("</style>", "</style>" + iframe_theme, 1)
    else:
        source = iframe_theme + source
    st.iframe(source, height=height, alt=alt)

init_db()
st.markdown("""<style>
:root{--p:#F5F2EC;--n:#202B40;--g:#7189A8;--l:#A6AFC6;--m:#B39BAF;--b:#C5A17E;--mist:#DCE3E9}
.stApp{background:radial-gradient(ellipse at 88% 18%,#B39BAF45,transparent 34%),radial-gradient(ellipse at 8% 43%,#7189A840,transparent 34%),linear-gradient(135deg,#202B40,#354159 56%,#5C5266);background-size:180% 180%;animation:ambient 24s ease-in-out infinite;color:var(--p)}@keyframes ambient{0%,100%{background-position:0 20%}50%{background-position:100% 80%}} .block-container{max-width:1240px;padding:7rem 2rem 3rem}
header[data-testid=stHeader]{background:transparent} [data-testid=stSidebar]{background:var(--mist)}
section[data-testid=stMain] h1,section[data-testid=stMain] h2{color:var(--p)}
.hero{background:radial-gradient(ellipse at 82% 48%,#B39BAF30,transparent 37%),radial-gradient(ellipse at 10% 20%,#7189A825,transparent 42%);padding:clamp(3rem,8vw,7rem) 0 4rem;min-height:70vh;display:grid;grid-template-columns:1.05fr .95fr;align-items:center;gap:3rem}
.hero-btn{display:inline-block;text-decoration:none;padding:.85rem 1.25rem;border-radius:999px;margin:.35rem .35rem .2rem 0;font-weight:650;transition:transform .2s,box-shadow .2s}.hero-btn:hover{transform:translateY(-2px);box-shadow:0 7px 20px #202B4020}.hero-btn.primary{background:#202B40;color:#F5F2EC}.hero-btn.secondary{background:#C5A17E;color:#202B40}.hero h1{font-size:clamp(3rem,7vw,6.6rem);letter-spacing:-.065em;line-height:.94;margin:0;color:var(--n)}
.eyebrow{text-transform:uppercase;letter-spacing:.2em;color:var(--g);font-size:.76rem;font-weight:700}
.lead{font-size:1.17rem;line-height:1.7;max-width:630px;color:#43536B}
.brain-stage{min-height:420px;border-radius:48% 52% 46% 54%;background:radial-gradient(ellipse,#DCE3E9 0%,#F5F2EC 68%);display:grid;place-items:center;position:relative;overflow:hidden}
.brain-stage canvas{width:100%;height:420px}.section{padding:3.5rem;border:1px solid #A6AFC6;border-radius:24px;margin:2rem 0;background:#F5F2EC;color:#202B40}.section:not(.footer) h2,.section:not(.footer) p{color:#202B40}.footgrid{display:grid;grid-template-columns:repeat(4,1fr);gap:1.5rem;margin:2rem 0}.footer a{color:#202B40}.footer a:hover{color:#7189A8}@media(max-width:700px){.footgrid{grid-template-columns:repeat(2,1fr)}}.section h2{font-size:clamp(2.2rem,4vw,3.8rem);letter-spacing:-.04em}
.card{background:linear-gradient(145deg,#DCE3E9,#A6AFC630);border-top:3px solid #B39BAF;border:1px solid #A6AFC6;border-radius:18px;padding:1.5rem;min-height:190px;transition:transform .25s,box-shadow .25s}.card:hover{transform:perspective(900px) rotateY(-2deg) translateY(-5px);box-shadow:0 12px 28px #202B4018}.card .num{color:#7189A8;font-size:.8rem;letter-spacing:.14em}
.brand{display:flex;align-items:center;gap:.8rem}.nav-actions{display:flex;gap:.7rem;align-items:center}.nav-cta{background:#B39BAF;padding:.65rem 1rem;border-radius:99px;color:#202B40!important}.section,#accueil{scroll-margin-top:100px}.footer{background:#202B40;color:#F5F2EC;border-radius:22px;padding:3rem;margin-top:3rem}.footer a{color:#F5F2EC}.footer .brand img{width:96px;height:78px}.st-key-public_chat_popover{position:fixed;right:24px;bottom:22px;z-index:1000}.st-key-public_chat_popover>div>button{width:62px;height:62px;min-width:62px;border:0;border-radius:50%;background:linear-gradient(135deg,#B39BAF,#A6AFC6);box-shadow:0 10px 28px #202B4038;color:#202B40;padding:0;transition:transform .2s,box-shadow .2s}.st-key-public_chat_popover>div>button:hover{transform:translateY(-3px);box-shadow:0 14px 34px #202B4050}.st-key-public_chat_popover [data-testid="stPopoverBody"]{width:min(390px,calc(100vw - 28px));max-width:none;height:min(590px,calc(100vh - 110px));border-radius:20px;border:1px solid #A6AFC6;background:#F5F2EC;box-shadow:0 24px 70px #202B4050}.st-key-public_chat_history{background:linear-gradient(180deg,#DCE3E9,#F5F2EC);border-radius:14px;padding:.45rem}.st-key-public_chat_history [data-testid="stChatMessage"]{border-radius:15px;padding:.8rem 1rem;margin:.5rem 0}.navbar{position:fixed;left:50%;transform:translateX(-50%);width:min(1240px,calc(100% - 32px));top:10px;z-index:10;display:grid;grid-template-columns:auto 1fr;gap:1rem;align-items:center;padding:.55rem 1rem;background:#F5F2ECEB;backdrop-filter:blur(16px);border:1px solid #A6AFC655;border-radius:18px;box-shadow:0 12px 35px #202B4020}
div[data-testid="stForm"]:has(input[placeholder="Rechercher..."]){position:fixed;z-index:20;top:18px;right:max(16px,calc((100vw - 1240px)/2 + 16px));width:290px;background:transparent!important;border:0!important;padding:0!important}div[data-testid="stForm"]:has(input[placeholder="Rechercher..."]){height:52px!important;min-height:0!important;overflow:visible!important}div[data-testid="stForm"]:has(input[placeholder="Rechercher..."])>div[data-testid="stVerticalBlock"]{display:flex!important;flex-direction:row!important;align-items:flex-end!important;gap:.45rem;height:52px!important;min-height:0!important}div[data-testid="stForm"]:has(input[placeholder="Rechercher..."]) [data-testid="stElementContainer"]:has([data-testid="stTextInput"]){flex:1 1 auto;min-width:0}div[data-testid="stForm"]:has(input[placeholder="Rechercher..."]) [data-testid="stElementContainer"]:has([data-testid="stFormSubmitButton"]){flex:0 0 auto;width:auto}div[data-testid="stForm"]:has(input[placeholder="Rechercher..."]) [data-testid="stFormSubmitButton"] button{height:40px;width:42px;min-width:42px;padding:.3rem!important;border:0!important;border-radius:10px;background:#202B40!important;color:#F5F2EC!important}div[data-testid="stForm"]:has(input[placeholder="Rechercher..."]) [data-testid="stFormSubmitButton"] [data-testid="stIconMaterial"]{color:#F5F2EC!important;font-size:1rem!important}.st-key-catalog_search button{height:40px;width:42px;min-width:42px;padding:.35rem!important;border-radius:10px;background:#202B40!important;color:#F5F2EC!important}.st-key-catalog_search button [data-testid="stIconMaterial"]{color:#F5F2EC!important;font-size:1rem!important}.navlinks{display:flex;justify-content:center;justify-self:center;width:min(100%,440px);gap:clamp(.55rem,2vw,1.5rem);font-size:.9rem;white-space:nowrap}.nav-actions{display:flex;align-items:center;gap:.45rem;white-space:nowrap}.nav-actions a{font-size:.82rem;padding:.55rem .75rem;border-radius:999px}.navbar a,.footer a{color:#202B40;text-decoration:none}.navbar a:hover{color:#7189A8}
@media(max-width:1040px){.navbar{gap:.55rem}.navlinks{width:min(100%,360px);gap:.5rem;font-size:.78rem}div[data-testid="stForm"]:has(input[placeholder="Rechercher..."]){width:190px;right:max(12px,calc((100vw - 1040px)/2 + 12px))}}@media(max-width:760px){.navbar{grid-template-columns:auto 1fr auto;gap:.35rem;padding:.35rem .55rem}.navbar img{width:72px!important;height:56px!important}.navlinks{display:none}.nav-actions{display:none}div[data-testid="stForm"]:has(input[placeholder="Rechercher..."]){top:78px;left:16px;right:16px;width:auto}div[data-testid="stForm"]:has(input[placeholder="Rechercher..."]) [data-testid="stFormSubmitButton"] button{font-size:.75rem!important;min-width:0;padding:.5rem .6rem!important}div[data-testid="stForm"]:has(input[placeholder="Rechercher..."]) [data-testid="stFormSubmitButton"] [data-testid="stIconMaterial"]{font-size:1rem!important;width:1rem!important;height:1rem!important}.hero{grid-template-columns:1fr;min-height:auto}.brain-stage{min-height:300px}.brain-stage canvas{height:300px}}
@media(prefers-reduced-motion:reduce){*,*:before,*:after{scroll-behavior:auto!important;animation:none!important;transition:none!important}}
header[data-testid="stHeader"]{pointer-events:none}
header[data-testid="stHeader"] button, header[data-testid="stHeader"] a{pointer-events:auto}
.navbar{z-index:999995!important}
div[data-testid="stForm"]:has(input[placeholder="Rechercher..."]){z-index:999996!important}.st-key-hero_actions button{color:#F4EEDF!important}
.st-key-top_register button{background:transparent!important;border:2px solid #FFFFFF!important}</style>""",unsafe_allow_html=True)
appliquer_theme()

if "user" not in st.session_state: st.session_state.user=None
if st.session_state.get("session_token"):
    st.session_state.user = validate_session(st.session_state.session_token)

elif st.session_state.user:
    st.session_state.user = None
if "auth_view" not in st.session_state: st.session_state.auth_view=False
if st.user.get("is_logged_in") and not st.session_state.user:
    from brain_tumor_ai.services.auth import get_user_profile
    mail = str(st.user.get("email", "")).strip().lower()
    if mail and get_user_profile(mail):
        if st.user.get("email_verified") in (True, "true"):
            st.session_state.session_token = create_session(mail)
            st.session_state.user = mail
            st.query_params.clear()
        else:
            st.session_state.social_error = "E-mail non vérifié : utilisez votre mot de passe."
    elif mail and not st.session_state.get("social_redirect"):
        st.session_state.social_redirect = True
        st.query_params["page"] = "register"
if st.session_state.user:
    from brain_tumor_ai.services.auth import get_user_profile, update_user_profile, change_password, delete_user
    profile=get_user_profile(st.session_state.user)
    if not profile:
        st.session_state.user=None
        st.rerun()
    if st.session_state.get("auth_notice"):
        st.success(st.session_state.pop("auth_notice"))

    with st.sidebar:
        st.image("app/static/brain-council-ai-logo.png",width=145)
        st.markdown("**BRAIN COUNCIL AI**")
        st.caption(f"{profile.get('first_name') or profile['name']} | {profile.get('role','compte')}")
        if st.session_state.get("dashboard_page") == "Vue d'ensemble":
            st.session_state.dashboard_page = "Dashboard"
        pages = [
            "Patient Upload", "Classification Report", "Dashboard", "Analyser", "MRI Dataset Testing", "Historique",
            "Profil et compte", "Assistant", "Contact",
        ]
        if profile.get("role") == "admin":
            pages.append("Utilisateurs")
        pending_page = st.session_state.pop("pending_dashboard_page", None)
        if pending_page in pages:
            st.session_state["dashboard_page"] = pending_page
        navigation_icons = {
            "Patient Upload": chr(8682),
            "Classification Report": chr(9636),
            "Dashboard": chr(9635), "Analyser": chr(8982), "Historique": chr(9719),
            "Profil et compte": chr(9673), "Assistant": chr(10022), "Contact": chr(9993),
            "Utilisateurs": chr(9823), "MRI Dataset Testing": chr(9670),
        }
        if profile.get("role")=="admin":
            page=st.radio("Navigation",pages,key="dashboard_page")
        else:
            page=st.radio("Navigation",pages,key="dashboard_page",format_func=lambda value:f"{navigation_icons.get(value, chr(8226))}  {value}")
        if page!="Utilisateurs":
            st.markdown("""<style>
            /* Authenticated workspace only: public landing/auth CSS remains untouched. */
            .stApp{background:#F5F7FA!important;color:#171923!important}
            section[data-testid="stMain"]{background:#F5F7FA}
            section[data-testid="stMain"] h1,section[data-testid="stMain"] h2,section[data-testid="stMain"] h3{color:#171923!important;letter-spacing:-.025em}
            section[data-testid="stMain"] p,section[data-testid="stMain"] label{color:#4B5565}
            [data-testid="stSidebar"]{background:#fff!important;border-right:1px solid #E5E7EB}
            [data-testid="stSidebar"] *{color:#263746}
            [data-testid="stSidebar"] [role=radiogroup] label{border-radius:8px;padding:.35rem .5rem;transition:background .15s}
            [data-testid="stSidebar"] [role=radiogroup] label:hover{background:#EAF2FF}
            .block-container{max-width:1440px;padding-top:2.25rem;padding-bottom:3rem}
            [data-testid="stMetric"],[data-testid="stVerticalBlockBorderWrapper"],.st-key-profile_panel{background:#fff!important;border:1px solid #E5E7EB!important;border-radius:12px!important;box-shadow:0 1px 3px #1720330a!important}
            [data-testid="stMetric"]{padding:1rem 1.1rem}.st-key-profile_panel{padding:1.25rem}
            [data-testid="stMetricLabel"]{color:#737B8C!important}[data-testid="stMetricValue"]{color:#171923!important}
            .private-eyebrow{font-size:.74rem;letter-spacing:.12em;text-transform:uppercase;color:#737B8C;margin-bottom:.3rem}
            .private-lead{font-size:1rem;color:#737B8C!important;margin-top:-.35rem;margin-bottom:1.5rem}
            .private-card{background:#fff;border:1px solid #E5E7EB;border-radius:12px;padding:1rem 1.1rem;height:100%}
            .private-card h3{font-size:1rem;margin:.2rem 0 .45rem}.private-card p{font-size:.9rem;margin:0;color:#737B8C}
            .st-key-model_card_irm_2d,.st-key-model_card_irm_3d,.st-key-model_card_tcga{min-height:230px;box-sizing:border-box}
            .private-badge{display:inline-block;padding:.22rem .55rem;border-radius:99px;font-size:.75rem;font-weight:650;background:#EAF2FF;color:#2563EB}
            .private-badge.ok{background:#DCFCE7;color:#15803D}.private-badge.warn{background:#FEF3C7;color:#B45309}.private-badge.off{background:#F3F4F6;color:#6B7280}.private-badge.error{background:#FEE2E2;color:#B91C1C}
            [data-testid="stDataFrame"]{border:1px solid #E5E7EB;border-radius:10px;overflow:hidden}
            .stButton>button,.stFormSubmitButton>button,[data-testid="stDownloadButton"]>button{border-radius:8px!important;box-shadow:none!important}
            .stButton>button[kind="primary"],.stFormSubmitButton>button[kind="primary"]{background:#2563EB!important}
            [data-testid="stChatMessage"]{border-radius:12px!important;padding:.35rem .5rem;margin:.45rem 0!important}
            body .stApp [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]){flex-direction:row-reverse!important}
            body .stApp [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"]{background:#007198!important;color:#fff!important;border-radius:16px 16px 4px 16px!important;padding:.7rem 1rem!important;margin-left:auto!important;max-width:78%!important}
            body .stApp [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] p{color:#fff!important}
            body .stApp [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stChatMessageContent"]{background:#fff!important;border:1px solid #E5E7EB!important;border-radius:16px 16px 16px 4px!important;padding:.7rem 1rem!important;max-width:88%!important}
            [data-testid="stChatInput"]{border:1px solid #D8DEE8;border-radius:12px;background:#fff}
            [data-testid="stChatInput"] textarea{min-height:72px!important}
            /* Higher specificity keeps the private palette ahead of the shared landing theme. */
            body .stApp{background:#F5F7FA!important;color:#171923!important}
            body [data-testid="stAppViewContainer"]{background:#F5F7FA!important}
            body [data-testid="stSidebar"]{background:#FFFFFF!important;border-right:1px solid #E5E7EB!important}
            body [data-testid="stSidebar"] *{color:#263746!important}
            body .stApp [data-testid="stVerticalBlockBorderWrapper"]{background:#FFFFFF!important;border-color:#E5E7EB!important}
            body .stApp .st-key-model_card_irm_2d,body .stApp .st-key-model_card_irm_3d,body .stApp .st-key-model_card_tcga{background:#FFFFFF!important;border-radius:12px!important}
            body [data-testid="stSidebar"] [data-testid="stRadio"]>label{display:none!important}
            body [data-testid="stSidebar"] [data-testid="stRadioOption"]>div>div:first-child{display:none!important}
            body [data-testid="stSidebar"] [data-testid="stRadioOption"]>div{gap:.25rem!important}
            body [data-testid="stSidebar"] [data-testid="stRadioOption"]{padding:.55rem .7rem!important;margin:.12rem 0!important}
            body [data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"]{font-weight:650!important}
            body .stApp [data-baseweb="tab-highlight"]{background:#2563EB!important}
            body .stApp [data-baseweb="tab-border"]{background:#E5E7EB!important}
            body .stApp h1,body .stApp h2,body .stApp h3{color:#171923!important}
            body .stApp .stButton>button,body .stApp .stFormSubmitButton>button,body .stApp [data-testid="stDownloadButton"]>button{background:#2563EB!important;color:#FFFFFF!important;border-radius:8px!important}
            body .stApp .stButton>button *,body .stApp .stFormSubmitButton>button *,body .stApp [data-testid="stDownloadButton"]>button *{color:#FFFFFF!important}
            body .stApp [data-testid="stBaseButton-primary"]{background:#2563EB!important;color:#FFFFFF!important}
            body .stApp [data-testid="stRadio"] input{accent-color:#2563EB!important}
            body .stApp [data-testid="stRadioOption"][data-selected="true"]{background:#EAF2FF!important;border-radius:9px}
            body .stApp [data-testid="stRadioOption"][data-selected="true"]>div>div:first-child{background:#EAF2FF!important;border:1px solid #2563EB!important}
            body .stApp [data-testid="stRadioOption"][data-selected="true"]>div>div:first-child>div:first-child{background:#2563EB!important;border-color:#2563EB!important}
            body [data-testid="stAppDeployButton"],body [data-testid="stMainMenuButton"]{display:none!important}
            @media(max-width:760px){.block-container{padding:1.25rem .85rem 2rem}.private-card{padding:.85rem}[data-testid="stChatMessage"] [data-testid="stChatMessageContent"]{max-width:94%!important}.stHorizontalBlock{gap:.65rem!important}.st-key-private_chat_messages{height:360px!important}}
            </style>""",unsafe_allow_html=True)
        st.divider()
        if st.button("Se déconnecter",width="stretch"):
            revoke_session(st.session_state.get("session_token"));st.session_state.session_token=None;st.session_state.user=None;st.session_state.public_chat=[];st.logout() if st.user.get("is_logged_in") else st.rerun()
    if page!="Utilisateurs":
        st.html("<script>const k='bcai_private_sidebar_initialized';if(window.innerWidth>=900&&!window.sessionStorage.getItem(k)){const button=window.parent.document.querySelector('[data-testid=stExpandSidebarButton]');if(button){window.sessionStorage.setItem(k,'1');button.click();}}</script>",unsafe_allow_javascript=True)
    if page=="Patient Upload":
        render_patient_upload(st.session_state.user)
    elif page=="Classification Report":
        render_classification_report(st.session_state.user)
    elif page=="Dashboard":
        from dashboard_components import render_dashboard
        try:
            with st.spinner("Chargement des indicateurs de votre espace..."):
                dashboard_data=dashboard_metrics(st.session_state.user,admin=profile.get("role")=="admin")
        except sqlite3.Error as error:
            st.error("Impossible de charger les indicateurs depuis la base de données.")
            st.caption(str(error))
            st.stop()
        render_dashboard(
            dashboard_data,
            display_name=str(profile.get("first_name") or profile.get("name") or "utilisateur"),
            is_admin=profile.get("role")=="admin",
            models=inventory(),
            tcga_status=tcga_inference_status(),
        )
    elif page=="MRI Dataset Testing":
        render_mri_dataset_testing()
    elif page=="Analyser":
        st.title("Nouvelle analyse")
        st.markdown('<p class="private-lead">Importez un CSV de biomarqueurs pour lancer une inférence avec les modèles disponibles.</p>',unsafe_allow_html=True)
        modes=st.columns(4)
        tcga_status=tcga_inference_status()
        for col,title,description,available in zip(modes,["IRM 2D","IRM 3D","Biomarqueurs TCGA","Fusion multimodale"],["Images cerebrales 2D","Volumes cerebraux","Donnees genomiques CSV","Donnees combinees"],[False,False,tcga_status["available"],False]):
            with col:
                with st.container(border=True):
                    st.markdown(f"**{title}**")
                    st.caption(description)
                    if available: st.success("Inférence disponible")
                    elif title=="Biomarqueurs TCGA": st.warning("Indisponible dans cet environnement")
                    else: st.caption("Expérimental | inférence désactivée")
        modality=st.selectbox("Mode d'analyse",["Biomarqueurs TCGA","IRM 2D","IRM 3D","Fusion multimodale"])
        if modality=="Biomarqueurs TCGA":
            import importlib.util
            import pandas as pd
            from brain_tumor_ai.services.models import tcga_feature_requirements, tcga_predict
            with st.container(border=True):
                st.subheader("Configuration du modèle")
                target=st.selectbox("Cible TCGA",["IDH","MGMT","GRADE"])
                required=tcga_feature_requirements(target)
                st.caption(f"Contrat d'entrée : {len(required)} colonnes exactes. Aucune valeur manquante n'est imputée.")
                with st.expander("Afficher les colonnes requises"):
                    st.code("\n".join(required),language="text")
                template=pd.DataFrame(columns=required).to_csv(index=False).encode("utf-8")
                st.download_button("Télécharger le modèle CSV",template,file_name=f"tcga_{target.lower()}_template.csv",mime="text/csv")
            missing_runtime=[] if tcga_status["available"] else [tcga_status["reason"]]
            if missing_runtime: st.warning(tcga_status["reason"])
            upload_col,info_col=st.columns([1.2,.8],gap="large")
            with upload_col:
                with st.container(border=True):
                    st.subheader("Fichier de données")
                    st.caption("Deposez un fichier CSV ou parcourez vos fichiers.")
                    upload=st.file_uploader("Fichier CSV des caracteristiques TCGA",type=["csv"],key="tcga_upload",label_visibility="collapsed")
                    exam_id=st.text_input("Identifiant d'examen (facultatif)")
            with info_col:
                with st.container(border=True):
                    st.subheader("Format attendu")
                    st.write("CSV avec les noms de colonnes exacts du modèle choisi.")
                    st.caption("Les colonnes supplementaires sont ignorees; les valeurs requises manquantes declenchent une erreur. Les fichiers IRM ne sont pas traites dans cette version.")
            frame=None
            if upload is not None:
                try:
                    frame=pd.read_csv(upload)
                    st.success(f"Fichier charge : {len(frame)} ligne(s), {len(frame.columns)} colonne(s).")
                    with st.expander("Apercu des données"):
                        st.dataframe(frame.head(8),width="stretch",hide_index=True)
                except Exception as error:
                    st.error(f"Lecture CSV impossible : {error}")
            launch=st.button("Lancer l'analyse TCGA",type="primary",disabled=upload is None or not tcga_status['available'],width="stretch")
            if launch and frame is not None:
                try:
                    with st.spinner("Inférence TCGA en cours..."):
                        started=time.perf_counter()
                        result=tcga_predict(target,frame)
                        duration_ms=round((time.perf_counter()-started)*1000,2)
                    result=[{**item,"duration_ms":duration_ms} for item in result]
                    analysis_id=add_analysis(st.session_state.user,"Biomarqueurs TCGA",result,exam_id=exam_id.strip() or None,status="completed",model_name=f"TCGA {target}")
                    st.success(f"Analyse #{analysis_id} terminée | {len(result)} résultat(s)")
                    output=pd.DataFrame([{"Prediction":item.get("label"),"Probabilites":" | ".join(f"{label}: {value:.3f}" for label,value in (item.get("probability_by_class") or {}).items()) or "Non fournies","Modèle":item.get("model"),"Duree (ms)":item.get("duration_ms")} for item in result])
                    st.dataframe(output,width="stretch",hide_index=True)
                    report={"analysis_id":analysis_id,"modality":"Biomarqueurs TCGA","model":f"TCGA {target}","results":result,"limitation":"Prototype de recherche; ne constitue pas un dispositif médical."}
                    st.download_button("Exporter le rapport JSON",json.dumps(report,ensure_ascii=False,indent=2).encode("utf-8"),file_name=f"analysis_{analysis_id}.json",mime="application/json")
                    with st.expander("Informations techniques"):
                        st.json([{"model":item.get("model"),"sha256":item.get("sha256"),"versions":item.get("versions")} for item in result])
                except Exception as error:
                    st.error(f"Fichier ou inférence indisponible : {error}")
        elif modality=="IRM 2D":
            st.warning("Inférence indisponible")
            st.write("Les checkpoints disponibles sont des classifieurs ResNet 3 canaux, tandis que le code fourni est un U-Net de segmentation 4 canaux. L'architecture exacte et le prétraitement ne sont pas établis; aucun fichier ne sera analyse.")
        elif modality=="IRM 3D":
            st.warning("Inférence indisponible")
            st.write("Les checkpoints disponibles sont des classifieurs 3D a 2 canaux, tandis que le code fourni est un U-Net de segmentation 4 canaux. La configuration exacte n'est pas etablie; aucun volume ne sera analyse.")
        else:
            st.warning("Fusion multimodale indisponible")
            st.write("Aucun manifeste patient commun ni pipeline reproductible d'alignement des modalites n'est disponible.")
    elif page=="Historique":
        st.title("Historique des analyses")
        st.markdown('<p class="private-lead">Consultez, filtrez et ouvrez les détails de vos analyses precedentes.</p>',unsafe_allow_html=True)
        all_history=recent_history(st.session_state.user)
        completed=sum(1 for item in all_history if (item.get("status") or "").lower() in {"completed","complete","success"})
        failed=sum(1 for item in all_history if (item.get("status") or "").lower() in {"failed","error"})
        from datetime import date,timedelta
        recent_cutoff=(date.today()-timedelta(days=30)).isoformat()
        recent_count=sum(1 for item in all_history if str(item.get("created_at",""))[:10]>=recent_cutoff)
        metric_cols=st.columns(4)
        for col,label,value in zip(metric_cols,["Total","Terminées","Échouées","30 derniers jours"],[len(all_history),completed,failed,recent_count]):
            col.metric(label,value)
        default_start=st.session_state.get("history_start",date.today()-timedelta(days=365))
        default_end=st.session_state.get("history_end",date.today())
        default_type=st.session_state.get("history_type","Tous")
        default_status=st.session_state.get("history_status","Tous")
        with st.form("history_filters",border=True):
            f1,f2,f3,f4,f5=st.columns([1,1,1,1,1.1])
            type_value=f1.selectbox("Type",["Tous"]+sorted({x["modality"] for x in all_history}),index=(["Tous"]+sorted({x["modality"] for x in all_history})).index(default_type) if default_type in ["Tous"]+sorted({x["modality"] for x in all_history}) else 0,key="history_type_input")
            statuses=["Tous"]+sorted({x.get("status") or "recorded" for x in all_history})
            status_value=f2.selectbox("Statut",statuses,index=statuses.index(default_status) if default_status in statuses else 0,key="history_status_input")
            query_value=f3.text_input("Identifiant d'analyse",value=st.session_state.get("history_query",""),key="history_query_input")
            start_value=f4.date_input("Depuis",value=default_start,key="history_start_input")
            end_value=f5.date_input("Jusqu'au",value=default_end,key="history_end_input")
            applied=st.form_submit_button("Appliquer",type="primary")
        if applied:
            st.session_state.history_type=type_value
            st.session_state.history_status=status_value
            st.session_state.history_query=query_value.strip()
            st.session_state.history_start=start_value
            st.session_state.history_end=end_value
        type_filter=st.session_state.get("history_type","Tous")
        status_filter=st.session_state.get("history_status","Tous")
        query=st.session_state.get("history_query","")
        start_date=st.session_state.get("history_start",default_start)
        end_date=st.session_state.get("history_end",default_end)
        filtered=all_history
        if type_filter!="Tous": filtered=[item for item in filtered if item["modality"]==type_filter]
        if status_filter!="Tous": filtered=[item for item in filtered if (item.get("status") or "recorded")==status_filter]
        filtered=[item for item in filtered if start_date.isoformat()<=str(item.get("created_at",""))[:10]<=end_date.isoformat()]
        if query.isdigit(): filtered=[item for item in filtered if str(item["id"])==query]
        elif query: filtered=[]
        if not filtered:
            st.info("Aucune analyse ne correspond aux filtres.")
        else:
            st.markdown("#### Analyses")
            for item in filtered:
                status=(item.get("status") or "recorded").lower()
                tone="ok" if status in {"completed","complete","success"} else "warn" if status in {"pending","queued","waiting"} else "off" if status in {"recorded","running","in_progress"} else "error" if status in {"failed","error"} else "off"
                with st.container(border=True):
                    row=st.columns([1.35,1.4,1,1,.75])
                    row[0].caption(item["created_at"])
                    row[1].markdown(f"**{html.escape(item['modality'])}**  \n{html.escape(item.get('model_name') or 'Modèle non renseigne')}")
                    row[2].caption("Duree")
                    try:
                        payload=json.loads(item.get("result_json") or "null")
                        payload_rows=payload if isinstance(payload,list) else [payload]
                        durations=[entry.get("duration_ms") for entry in payload_rows if isinstance(entry,dict) and entry.get("duration_ms") is not None]
                        row[2].write(f"{durations[0]} ms" if durations else "-")
                    except (TypeError,json.JSONDecodeError): row[2].write("-")
                    row[3].markdown(f'<span class="private-badge {tone}">{html.escape(status)}</span>',unsafe_allow_html=True)
                    if row[4].button("Details",key=f"history_open_{item['id']}"):
                        st.session_state.history_selected_id=item["id"]
            selected=next((item for item in filtered if item["id"]==st.session_state.get("history_selected_id")),None)
            if selected:
                st.markdown("#### Details de l'analyse")
                d1,d2,d3=st.columns(3)
                d1.caption("Identifiant");d1.write(f"#{selected['id']}")
                d2.caption("Date et heure");d2.write(selected["created_at"])
                d3.caption("Statut");d3.write(selected.get("status") or "recorded")
                d1.caption("Type de données");d1.write(selected["modality"])
                d2.caption("Modèle");d2.write(selected.get("model_name") or "Non renseigne")
                d3.caption("Identifiant d'examen");d3.write(selected.get("exam_id") or "-")
                try: result_payload=json.loads(selected["result_json"])
                except (TypeError,json.JSONDecodeError): result_payload=selected["result_json"]
                st.json(result_payload)
                st.download_button("Exporter le rapport JSON",json.dumps(selected,ensure_ascii=False,indent=2).encode("utf-8"),file_name=f"analysis_{selected['id']}.json",mime="application/json")
    elif page=="Profil et compte":
        st.title("Paramètres du compte")
        st.markdown('<p class="private-lead">Gérez votre profil, la sécurité et les informations du compte.</p>',unsafe_allow_html=True)
        account_tab,security_tab,management_tab=st.tabs(["Mon compte","Securite","Gestion du compte"])
        with account_tab:
            with st.container(border=True):
                st.markdown(f"### {html.escape(str(profile.get('first_name') or profile.get('name') or 'Compte'))}")
                st.caption(f"Rôle du compte : {html.escape(str(profile.get('role') or 'non renseigne'))}")
                with st.form("profile_update"):
                    left,right=st.columns(2)
                    with left:
                        first=st.text_input("Prenom",value=profile.get("first_name") or "")
                        name=st.text_input("Nom",value=profile.get("name") or "")
                        email=st.text_input("Adresse e-mail",value=profile["email"],disabled=True)
                    with right:
                        phone=st.text_input("Telephone",value=profile.get("phone") or "")
                        cin=st.text_input("CIN",value=profile.get("cin") or "")
                        sex=st.selectbox("Sexe",["Femme","Homme"],index=0 if profile.get("sex")=="Femme" else 1)
                    purpose=st.selectbox("Profil d'utilisation",["Chercheur","\u00c9tudiant","Patient"],index={"Chercheur":0,"\u00c9tudiant":1,"Patient":2}.get(profile.get("purpose"),0))
                    if st.form_submit_button("Enregistrer les modifications",type="primary"):
                        try:
                            update_user_profile(st.session_state.user,name=name,first_name=first,phone=phone,cin=cin,sex=sex,purpose=purpose)
                            st.success("Profil mis à jour.")
                            st.rerun()
                        except ValueError as error: st.error(str(error))
        with security_tab:
            with st.container(border=True):
                st.subheader("Mot de passe")
                st.caption("Votre mot de passe actuel n'est jamais affiche. Les mots de passe sont verifies par le service d'authentification.")
                with st.form("password_update"):
                    current=st.text_input("Mot de passe actuel",type="password")
                    new_password=st.text_input("Nouveau mot de passe (10 caracteres minimum)",type="password")
                    confirm=st.text_input("Confirmer le nouveau mot de passe",type="password")
                    if st.form_submit_button("Changer le mot de passe",type="primary"):
                        if new_password!=confirm: st.error("Les mots de passe ne correspondent pas.")
                        else:
                            try: change_password(st.session_state.user,current,new_password);st.success("Mot de passe modifié. Reconnectez-vous si votre session a expire.")
                            except ValueError as error: st.error(str(error))
        with management_tab:
            with st.container(border=True):
                st.subheader("Informations du compte")
                st.write("Statut : Actif" if profile.get("active") else "Statut : Inactif")
                st.caption("La date de creation et la gestion des preferences ne sont pas disponibles dans le schema actuel.")
            st.markdown("#### Supprimer le compte")
            st.warning("Cette action supprime le compte, ses analyses et son historique de conversation.")
            with st.form("delete_account"):
                verify=st.text_input("Confirmer avec votre mot de passe",type="password")
                acknowledged=st.checkbox("Je confirme la suppression definitive de mon compte et de ses données.")
                if st.form_submit_button("Supprimer mon compte"):
                    if not acknowledged: st.error("Cochez la confirmation explicite.")
                    elif not authenticate(st.session_state.user,verify): st.error("Le mot de passe est incorrect.")
                    else:
                        delete_user(st.session_state.user)
                        st.session_state.user=None
                        st.session_state.public_chat=[]
                        st.query_params.clear()
                        st.rerun()
    elif page=="Utilisateurs":
        from brain_tumor_ai.services.auth import admin_users, set_user_role, set_user_active, admin_delete_user
        st.title("Utilisateurs")
        users=admin_users(st.session_state.user)
        st.dataframe(users, hide_index=True, width="stretch")
        with st.form("admin_user_update"):
            target=st.selectbox("Compte",[u["email"] for u in users])
            role=st.selectbox("Rôle",["admin","chercheur","étudiant","patient"])
            active=st.checkbox("Compte actif",value=True)
            if st.form_submit_button("Enregistrer"):
                set_user_role(st.session_state.user,target,role);set_user_active(st.session_state.user,target,active);st.success("Compte mis à jour.")
        with st.form("admin_user_delete"):
            delete_target=st.selectbox("Compte à supprimer",[u["email"] for u in users],key="admin_delete_target")
            confirm_delete=st.checkbox("Confirmer la suppression définitive",key="admin_delete_confirm")
            if st.form_submit_button("Supprimer le compte"):
                if not confirm_delete: st.error("Cochez la confirmation explicite.")
                else:
                    try: admin_delete_user(st.session_state.user,delete_target);st.success("Compte supprimé.");st.rerun()
                    except ValueError as error: st.error(str(error))
    elif page == "Assistant":
        st.markdown(
            """<style>
.st-key-private_chat_shell{max-width:1320px;margin:0 auto}
.st-key-private_assistant_topbar [data-testid="stHorizontalBlock"]{align-items:center!important;gap:.45rem!important}
.private-assistant-header{display:flex;align-items:center;gap:.8rem;min-height:58px}
.private-assistant-mark{display:grid;place-items:center;flex:0 0 42px;height:42px;border-radius:12px;background:#E7F1F4;color:#007198}
.private-assistant-mark svg{width:21px;height:21px}
.private-assistant-title{margin:0;color:#253746;font-size:1.55rem;font-weight:650;letter-spacing:-.035em;line-height:1.2}
.private-assistant-subtitle{margin:.22rem 0 0;color:#657480;font-size:.88rem}
.private-assistant-status{display:flex;align-items:center;gap:.42rem;margin-top:.32rem;color:#687A83;font-size:.72rem}
.private-assistant-status-dot{width:7px;height:7px;border-radius:50%;background:#609782}
.st-key-new_private_conversation button{width:40px!important;height:40px!important;min-width:40px!important;min-height:40px!important;padding:0!important;border:1px solid #DCE5E9!important;border-radius:50%!important;background:#fff!important;color:#007198!important}
.st-key-new_private_conversation button:hover{background:#EAF3F5!important;border-color:#A9C9D1!important}
.st-key-private_chat_shell [data-testid="stHorizontalBlock"]{align-items:flex-start!important;gap:1.2rem!important}
.st-key-private_chat_list{padding:.15rem .65rem .2rem .1rem;border-right:1px solid #E5EAED}
.st-key-private_chat_list h3{margin:.2rem 0 .75rem;font-size:.95rem;font-weight:620;letter-spacing:0}
.st-key-private_chat_list [data-testid="stSelectbox"]>label{display:none}
.st-key-private_chat_list [data-baseweb="select"]>div{background:#fff!important;border-color:#DCE5E9!important;border-radius:9px!important}
html body .stApp .st-key-private_chat_list .react-aria-ComboBox>div{background:#fff!important;border:1px solid #DCE5E9!important;border-radius:9px!important}
html body .stApp .st-key-private_chat_list [role="combobox"]{background:transparent!important;border:0!important;color:#425762!important}
.st-key-private_chat_panel{max-width:920px;margin:0 auto}
.st-key-private_chat_panel [data-testid="stChatMessage"]{display:flex!important;gap:.5rem!important;margin:.75rem 0!important;padding:0!important;background:transparent!important;border:0!important}
.st-key-private_chat_panel [data-testid="stChatMessageAvatarUser"],.st-key-private_chat_panel [data-testid="stChatMessageAvatarAssistant"]{width:24px!important;height:24px!important;min-width:24px!important;font-size:.8rem!important;background:transparent!important;color:#617983!important}
.st-key-private_chat_panel [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]){flex-direction:row-reverse!important}
.st-key-private_chat_panel [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"]{width:fit-content!important;max-width:min(78%,680px)!important;margin-left:auto!important;padding:.65rem .9rem!important;border:0!important;border-radius:15px 15px 4px 15px!important;background:#007198!important;color:#fff!important}
.st-key-private_chat_panel [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] p{color:#fff!important}
.st-key-private_chat_panel [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stChatMessageContent"]{width:fit-content!important;max-width:min(92%,780px)!important;padding:.65rem .9rem!important;border:0!important;border-radius:4px 14px 14px 14px!important;background:#EEF3F5!important;color:#34454E!important}
.st-key-private_chat_panel [data-testid="stChatMessageContent"]{font-size:.92rem;line-height:1.6}
.st-key-private_chat_panel [data-testid="stChatMessageContent"] h1,.st-key-private_chat_panel [data-testid="stChatMessageContent"] h2,.st-key-private_chat_panel [data-testid="stChatMessageContent"] h3{margin:.25rem 0 .55rem;font-size:1rem;line-height:1.4}
.st-key-private_chat_panel [data-testid="stChatMessageContent"] pre{border-radius:8px}
.st-key-private_chat_messages{height:calc(100dvh - 390px)!important;min-height:280px!important;max-height:620px!important;overflow-y:auto!important;overscroll-behavior:contain;padding:.35rem .7rem!important;border:0!important;border-radius:0!important;background:transparent!important}
.private-assistant-welcome{max-width:640px;margin:clamp(1.5rem,7vh,4rem) auto 1rem;text-align:center}
.private-assistant-welcome-mark{display:grid;place-items:center;width:42px;height:42px;margin:0 auto .8rem;border-radius:13px;background:#E7F1F4;color:#007198}
.private-assistant-welcome-mark svg{width:22px;height:22px}
.private-assistant-welcome h2{margin:0 0 .4rem;color:#263746;font-size:1.22rem;font-weight:620;letter-spacing:-.02em}
.private-assistant-welcome p{margin:0;color:#657480;font-size:.91rem;line-height:1.55}
.st-key-private_chat_panel .st-key-assistant_suggestions{max-width:720px;margin:.7rem auto 1rem}
.st-key-private_chat_panel [data-testid="stButtonGroup"]{display:flex!important;flex-wrap:wrap!important;justify-content:center;gap:.45rem!important}
html body .stApp .st-key-private_chat_panel [data-testid="stButtonGroup"] button[role="radio"]{min-height:34px!important;height:auto!important;padding:.4rem .65rem!important;border:1px solid #DCE5E9!important;border-radius:10px!important;background:#fff!important;color:#425762!important;font-size:.78rem!important;line-height:1.35!important;transition:background .15s,border-color .15s!important}
html body .stApp .st-key-private_chat_panel [data-testid="stButtonGroup"] button[role="radio"]:hover{background:#EAF3F5!important;border-color:#98BEC8!important;color:#174A5A!important}
html body .stApp .st-key-private_chat_panel [data-testid="stButtonGroup"] button[role="radio"][aria-checked="true"]{background:#E7F1F4!important;border-color:#98BEC8!important;color:#174A5A!important}
html body .stApp:has(.st-key-private_chat_shell) [data-testid="stChatInput"].stChatInput{position:sticky!important;bottom:.4rem!important;z-index:5;height:auto!important;min-height:0!important;max-width:920px;margin:.6rem auto 0!important;padding:.35rem .45rem!important;border:1px solid #D5E0E4!important;border-radius:18px!important;background:#fff!important;box-shadow:0 2px 8px #2030400A!important}
html body .stApp:has(.st-key-private_chat_shell) [data-testid="stChatInput"]>div:first-child{height:auto!important;min-height:0!important;flex:0 0 auto!important;align-self:stretch!important}
html body .stApp:has(.st-key-private_chat_shell) [data-testid="stChatInput"]>div:first-child{background:#fff!important;border:0!important}
html body .stApp:has(.st-key-private_chat_shell) [data-testid="stChatInput"].stChatInput:focus-within{border-color:#87B5C0!important;box-shadow:0 0 0 3px #00719812!important}
html body .stApp:has(.st-key-private_chat_shell) [data-testid="stChatInput"] textarea{min-height:42px!important;max-height:150px!important;padding:.55rem .65rem!important;border:0!important;background:transparent!important;box-shadow:none!important;color:#34454E!important;font-size:.94rem!important}
html body .stApp:has(.st-key-private_chat_shell) [data-testid="stChatInput"] textarea::placeholder{color:#87949B!important}
html body .stApp:has(.st-key-private_chat_shell) [data-testid="stChatInput"] button{width:38px!important;height:38px!important;min-width:38px!important;min-height:38px!important;border-radius:50%!important;background:#007198!important;color:#fff!important}
html body .stApp:has(.st-key-private_chat_shell) [data-testid="stChatInput"] button:hover{background:#006585!important}
@media(max-width:760px){.st-key-private_assistant_topbar [data-testid="stHorizontalBlock"]{gap:.35rem!important}.st-key-private_assistant_topbar [data-testid="stHorizontalBlock"]>div:nth-child(1){flex:0 0 40px!important}.st-key-private_assistant_topbar [data-testid="stHorizontalBlock"]>div:nth-child(2){flex:1 1 auto!important;min-width:0!important}.st-key-private_assistant_topbar [data-testid="stHorizontalBlock"]>div:nth-child(3){display:none!important}.st-key-private_assistant_topbar [data-testid="stHorizontalBlock"]>div:nth-child(4){flex:0 0 42px!important}.st-key-private_chat_shell [data-testid="stHorizontalBlock"]{flex-direction:column!important;gap:.5rem!important}.st-key-private_chat_list{width:100%;padding:0 0 .55rem;border-right:0;border-bottom:1px solid #E5EAED}.st-key-private_chat_shell .st-key-private_chat_messages{height:clamp(140px,calc(100dvh - 620px),470px)!important;flex:0 0 clamp(140px,calc(100dvh - 620px),470px)!important;min-height:140px!important;max-height:470px!important;padding:.25rem!important}html body .stApp:has(.st-key-private_chat_shell) [data-testid="stChatInput"].stChatInput{position:fixed!important;left:1rem!important;right:1rem!important;top:auto!important;bottom:.4rem!important;width:auto!important;max-width:none!important;margin:0!important;z-index:1000!important}.private-assistant-header{gap:.55rem}.private-assistant-mark{flex-basis:36px;height:36px}.private-assistant-title{font-size:1.28rem}.private-assistant-subtitle{font-size:.8rem}.st-key-private_chat_panel [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"]{max-width:88%!important}.st-key-private_chat_panel [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stChatMessageContent"]{max-width:96%!important}}
@media(max-height:650px){.st-key-private_chat_shell .st-key-private_chat_messages{height:clamp(140px,calc(100dvh - 300px),470px)!important;min-height:140px!important}.private-assistant-welcome{margin:1rem auto .5rem}}
@media(min-height:700px){html body .stApp [data-testid="stMain"]:has(.st-key-private_chat_shell){overflow-y:hidden!important}}
@media(prefers-reduced-motion:reduce){.st-key-new_private_conversation button,.st-key-private_chat_panel [data-testid="stButtonGroup"] button[role="radio"]{transition:none!important}}
</style>""",
            unsafe_allow_html=True,
        )

        def start_private_conversation():
            new_id = create_conversation(st.session_state.user)
            st.session_state.active_private_chat = new_id
            st.session_state.private_chat_choice = new_id

        with st.container(key="private_assistant_topbar"):
            header_icon, header_title, header_status, header_action = st.columns(
                [.55, 5, 2, .5], vertical_alignment="center", gap="small"
            )
            with header_icon:
                st.markdown(
                    """<div class="private-assistant-mark" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M19.5 10.8a7.5 7.5 0 0 0-14.9-1.2A5.2 5.2 0 0 0 6 19.8h7.6a5.9 5.9 0 0 0 5.9-5.9v-3.1Z"/><path d="M12 7.5v9M8.2 12h7.6"/></svg></div>""",
                    unsafe_allow_html=True,
                )
            with header_title:
                st.markdown(
                    """<div class="private-assistant-header"><div>
<h1 class="private-assistant-title">Assistant IA</h1>
<p class="private-assistant-subtitle">Votre espace de conversation intelligent</p>
</div></div>""",
                    unsafe_allow_html=True,
                )
            with header_status:
                st.markdown(
                    '<div class="private-assistant-status"><span class="private-assistant-status-dot"></span>Ollama local · disponibilité testée à l’envoi</div>',
                    unsafe_allow_html=True,
                )
            with header_action:
                st.button(
                    "",
                    icon=":material/add:",
                    help="Nouvelle conversation",
                    key="new_private_conversation",
                    on_click=start_private_conversation,
                )

        if st.session_state.pop("dashboard_start_new_conversation", False):
            new_id=create_conversation(st.session_state.user)
            st.session_state.active_private_chat=new_id
            st.session_state.private_chat_choice=new_id
        conversations=list_conversations(st.session_state.user)
        if not conversations:
            first_conversation=create_conversation(st.session_state.user)
            conversations=list_conversations(st.session_state.user)
            st.session_state.active_private_chat=first_conversation
        valid_ids=[item["id"] for item in conversations]
        active_id=st.session_state.get("active_private_chat")
        if active_id not in valid_ids:
            active_id=valid_ids[0]
            st.session_state.active_private_chat=active_id
        if st.session_state.get("private_chat_choice") not in valid_ids:
            st.session_state.private_chat_choice=active_id
        with st.container(key="private_chat_shell"):
            left_chat,right_chat=st.columns([2.2,9.8],gap="large")
            with left_chat:
                with st.container(key="private_chat_list"):
                    st.markdown("### Conversations")
                    selected_id=st.selectbox("Conversations récentes",options=[item["id"] for item in conversations],format_func=lambda cid:next((item["title"] for item in conversations if item["id"]==cid),"Conversation"),key="private_chat_choice",label_visibility="collapsed")
                    st.session_state.active_private_chat=selected_id
                    selected_conversation=next(item for item in conversations if item["id"]==selected_id)
                    st.caption(f"Dernière activité · {selected_conversation['updated_at']}")
            with right_chat:
                with st.container(key="private_chat_panel"):
                    st.caption("Assistant de recherche · ne remplace pas un avis médical")
                    messages=chat_history(st.session_state.user,limit=100,conversation_id=selected_id)
                    suggested_prompt = None
                    with st.container(key="private_chat_messages",height=470,border=False):
                        if not messages:
                            st.markdown(
                                """<div class="private-assistant-welcome">
<div class="private-assistant-welcome-mark" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M19.5 10.8a7.5 7.5 0 0 0-14.9-1.2A5.2 5.2 0 0 0 6 19.8h7.6a5.9 5.9 0 0 0 5.9-5.9v-3.1Z"/><path d="M12 7.5v9M8.2 12h7.6"/></svg></div>
<h2>Bonjour, que souhaitez-vous explorer ?</h2>
<p>Je peux vous aider à comprendre les données, les modalités d’imagerie et les limites documentées des modèles du projet.</p>
</div>""",
                                unsafe_allow_html=True,
                            )
                            suggested_prompt = st.pills(
                                "Suggestions de questions",
                                [
                                    "Quels datasets sont disponibles dans le projet ?",
                                    "Quelle est la différence entre IRM 2D et IRM 3D ?",
                                    "Comment fonctionne la fusion multimodale ?",
                                    "Comment interpréter les résultats d'analyse ?",
                                    "Quelles sont les limites des modèles disponibles ?",
                                ],
                                key=f"assistant_suggestions_{selected_id}",
                                label_visibility="collapsed",
                                wrap=True,
                            )
                        for item in messages:
                            with st.chat_message(item["role"]):
                                st.markdown(item["content"])
                    prompt=st.chat_input("Posez votre question à Brain Council AI...",key="assistant_question",accept_file="multiple",accept_audio=True,file_type=["txt","md","csv","json","pdf"])
                    if prompt or suggested_prompt:
                        question=(prompt.text or "") if prompt else suggested_prompt
                        if prompt is not None and prompt.audio is not None:
                            st.warning("L'audio est reçu, mais la transcription n'est pas intégrée. Envoyez la question par écrit.")
                        file_context=""
                        if prompt is not None:
                            for file in prompt.files:
                                if file.type=="text/plain" or file.name.endswith((".txt",".md",".csv",".json")):
                                    try: file_context+=f"\nFichier : {file.name}\n"+file.getvalue().decode("utf-8")
                                    except Exception: st.warning(f"Lecture impossible : {file.name}")
                        if file_context: question+="\n\nFichiers joints :"+file_context
                        if question.strip():
                            add_chat_message(st.session_state.user,"user",question,selected_id)
                            context="\n".join(("Utilisateur : " if item["role"]=="user" else "Assistant : ")+item["content"] for item in messages[-24:])
                            context+="\nUtilisateur : "+question
                            from brain_tumor_ai.services.ollama import ask
                            try:
                                with st.spinner("Ollama prépare une réponse..."):
                                    answer=ask(context)
                                add_chat_message(st.session_state.user,"assistant",answer,selected_id)
                                st.rerun()
                            except Exception as error: st.error(f"Ollama ne répond pas : {error}")
    else:
        st.title("Contactez-nous")
        st.markdown('<p class="private-lead">Une question sur la plateforme ou son utilisation ? Notre equipe est a votre ecoute.</p>',unsafe_allow_html=True)
        contact_email=os.getenv("BRAIN_COUNCIL_EMAIL","").strip()
        contact_left,contact_right=st.columns([.85,1.15],gap="large")
        with contact_left:
            with st.container(border=True):
                st.subheader("Equipe et support")
                st.write("BRAIN COUNCIL AI | plateforme de recherche")
                if contact_email:
                    st.markdown(f"**E-mail**  \n[{html.escape(contact_email)}](mailto:{html.escape(contact_email,quote=True)})")
                else:
                    st.caption("Adresse de contact a configurer.")
                st.caption("Les messages sont enregistres dans SQLite. Aucun e-mail n'est envoye automatiquement.")
        with contact_right:
            with st.container(border=True):
                st.subheader("Envoyer un message")
                with st.form("contact"):
                    name=st.text_input("Nom complet")
                    email=st.text_input("Adresse e-mail")
                    request_type=st.selectbox("Type de demande",["Information","Support","Suggestion","Autre"])
                    subject=st.text_input("Sujet")
                    msg=st.text_area("Message",height=150,max_chars=5000)
                    if st.form_submit_button("Envoyer le message",type="primary",width="stretch"):
                        import re
                        name,email,subject,msg=name.strip(),email.strip(),subject.strip(),msg.strip()
                        if not all((name,email,subject,msg)):
                            st.error("Tous les champs sont obligatoires.")
                        elif not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+",email):
                            st.error("Verifiez le format de l'adresse e-mail.")
                        else:
                            add_message(name,email,f"[{request_type}] {subject}",msg)
                            st.success("Votre message a ete enregistre dans SQLite.")
    st.stop()

route=st.query_params.get("page","home")
if route in {"login","register"}:
    def changer_page(page):
        if page:
            st.query_params["page"] = page
        else:
            st.query_params.clear()

    def boutons_sociaux():
        css = """
        .st-key-auth_card [data-testid="stColumn"]:has(.st-key-auth_side){background:#007198;align-self:stretch}
        .st-key-auth_side{justify-content:center}
        .st-key-auth_side h2,.st-key-auth_side p,.st-key-auth_side button p{color:#FFFFFF!important}
        .st-key-auth_form [data-testid="stFormSubmitButton"] p{color:#FFFFFF!important}
        .st-key-auth_side button{border-color:#FFFFFF!important;color:#FFFFFF!important}
        .st-key-auth_form [data-testid="stSelectbox"]>div:last-child{background:#FFFFFF!important;border-radius:8px}
        .st-key-auth_form [data-testid="stSelectbox"]>div:last-child *{background:transparent!important;color:#263746!important;-webkit-text-fill-color:#263746}
        """
        base = "https://cdn.jsdelivr.net/gh/devicons/devicon@v2.16.0/icons"
        for cle in ["google", "facebook", "linkedin"]:
            css += f'.st-key-social_{cle} button{{background:transparent url("{base}/{cle}/{cle}-original.svg") center/32px no-repeat!important;border:0!important;box-shadow:none!important;min-height:46px}}'
            css += f'.st-key-social_{cle} button:hover{{transform:scale(1.15)}}'
            css += f'.st-key-social_{cle} button p{{opacity:0}}'
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
        st.caption("ou continuer avec")
        for col, nom in zip(st.columns(3), ["Google", "Facebook", "LinkedIn"]):
            if col.button(nom, key=f"social_{nom.lower()}", width="stretch"):
                try:
                    st.login(nom.lower())
                except Exception:
                    st.error(f"La connexion {nom} n'est pas encore configurée.")

    connexion = route == "login"
    # départ de chaque colonne : elles se croisent en glissant
    depart_panneau, depart_form = ("-160%", "62.5%") if connexion else ("160%", "-62.5%")

    st.markdown("""<style>
    .stApp{background:#F5EFE6;animation:none}
    .block-container{max-width:1000px;padding-top:4rem}
    .st-key-auth_card{background:#FFFFFF;border:1px solid #9AC8EB;border-radius:18px;overflow:hidden;box-shadow:0 25px 60px #0005}
    .st-key-auth_card [data-testid="stHorizontalBlock"]{gap:0;align-items:stretch}
    .st-key-auth_card [data-testid="stColumn"]{display:flex;flex-direction:column}
    .st-key-auth_card [data-testid="stColumn"]>div,.st-key-auth_side{flex:1}
    .st-key-auth_form{padding:2.5rem 3rem}
    .st-key-auth_form h2{color:#263746!important;text-align:center}
    .st-key-auth_form p,.st-key-auth_form label p{color:#263746!important}
    .st-key-auth_form [data-testid="stTextInputRootElement"],.st-key-auth_form [data-baseweb="select"]>div{background:#FFFFFF!important;border:1px solid #9AC8EB!important}
    .st-key-auth_form [data-testid="stTextInputRootElement"] *{background:transparent!important}
    .st-key-auth_form input{color:#263746!important;-webkit-text-fill-color:#263746;caret-color:#263746}
    .st-key-auth_form [data-baseweb="select"] *,.st-key-auth_form [data-testid="stTextInputRootElement"] button{color:#263746!important}
    .st-key-auth_form button[kind^="secondary"]{background:transparent;border:1px solid #9AC8EB;border-radius:99px}
    .st-key-auth_form [data-testid="stFormSubmitButton"] button{background:#0594D0!important;border:0;border-radius:99px;min-height:46px}
    .st-key-auth_form [data-testid="stFormSubmitButton"] p{color:#FFFFFF!important;font-weight:700}
    .st-key-auth_side{background:#007198;min-height:600px;justify-content:center;align-items:center;text-align:center;padding:2.5rem}
    .st-key-auth_side h2,.st-key-auth_side p{color:#FFFFFF!important;text-align:center}
    .st-key-auth_side button{background:transparent!important;border:2px solid #FFFFFF;border-radius:99px;color:#FFFFFF!important;padding:.6rem 2rem}
    @media(max-width:640px){.st-key-auth_side{min-height:260px}.st-key-auth_form{padding:1.5rem}}
    </style>""", unsafe_allow_html=True)

    st.markdown(f"""<style>
    @keyframes panneau_{route}{{from{{transform:translateX({depart_panneau})}}to{{transform:none}}}}
    @keyframes form_{route}{{from{{transform:translateX({depart_form});opacity:0}}to{{transform:none;opacity:1}}}}
    @media(min-width:641px) and (prefers-reduced-motion:no-preference){{
    .st-key-auth_card [data-testid="stColumn"]:has(.st-key-auth_side){{position:relative;z-index:2;animation:panneau_{route} .7s ease-in-out}}
    .st-key-auth_card [data-testid="stColumn"]:has(.st-key-auth_form){{animation:form_{route} .7s ease-in-out}}
    }}
    </style>""", unsafe_allow_html=True)
    appliquer_theme()

    with st.container(key="auth_card"):
        if connexion:
            form_col, side_col = st.columns([1.6, 1])
        else:
            side_col, form_col = st.columns([1, 1.6])

        with form_col:
            with st.container(key="auth_form"):
                if LOGO.exists():
                    st.image(str(LOGO), width=130)
                if connexion:
                    st.markdown("## Se connecter")
                    if st.session_state.get("social_error"):
                        st.error(st.session_state.pop("social_error"))
                    with st.form("login_page", border=False):
                        ident = st.text_input("Identifiant", placeholder="E-mail, nom d'utilisateur ou téléphone", label_visibility="collapsed")
                        password = st.text_input("Mot de passe", type="password", placeholder="Mot de passe", label_visibility="collapsed")
                        submitted = st.form_submit_button("Se connecter", width="stretch")
                    if submitted:
                        user = authenticate(ident, password)
                        if user:
                            st.session_state.session_token = create_session(user)
                            st.session_state.user = user
                            st.query_params.clear()
                            st.rerun()
                        else:
                            st.error("Identifiant ou mot de passe incorrect.")
                else:
                    st.markdown("## Créer un compte")
                    social = st.user.get("is_logged_in")
                    if social:
                        st.info("Complétez les champs pour terminer votre inscription.")
                    with st.form("register_page", border=False):
                        def champ(col, texte, **options):
                            return col.text_input(texte, placeholder=texte, label_visibility="collapsed", **options)
                        a, b = st.columns(2)
                        first = champ(a, "Prénom", value=st.user.get("given_name", "") if social else "")
                        last = champ(b, "Nom", value=st.user.get("family_name", "") if social else "")
                        email = champ(st, "E-mail", value=st.user.get("email", "") if social else "")
                        a, b = st.columns(2)
                        phone, cin = champ(a, "Téléphone"), champ(b, "CIN")
                        a, b = st.columns(2)
                        sex = a.selectbox("Sexe", ["Femme", "Homme"])
                        purpose = b.selectbox("Rôle", ["Chercheur", "Étudiant", "Patient"])
                        password = champ(st, "Mot de passe (10 caractères minimum)", type="password")
                        confirmation = champ(st, "Confirmer le mot de passe", type="password")
                        consent = st.checkbox("J'accepte les conditions d'utilisation et la politique de confidentialité.")
                        submitted = st.form_submit_button("Créer mon compte", width="stretch")
                    if submitted:
                        if not first.strip():
                            st.error("Le prénom est obligatoire.")
                        elif not cin.strip():
                            st.error("Le CIN est obligatoire.")
                        elif password != confirmation:
                            st.error("Les mots de passe ne correspondent pas.")
                        else:
                            try:
                                register(last, email, password, first_name=first, phone=phone, cin=cin, sex=sex, purpose=purpose, consent=consent)
                                normalized = email.strip().lower()
                                st.session_state.session_token = create_session(normalized)
                                st.session_state.user = normalized
                                st.query_params.clear()
                                st.rerun()
                            except ValueError as error:
                                st.error(str(error))
                boutons_sociaux()

        with side_col:
            with st.container(key="auth_side"):
                if connexion:
                    st.markdown("## Bon retour !\nPas encore de compte ?")
                    st.button("S'inscrire", on_click=changer_page, args=("register",))
                else:
                    st.markdown("## Bienvenue !\nVous avez déjà un compte ?")
                    st.button("Se connecter", on_click=changer_page, args=("login",))
                st.button("Retour à l'accueil", on_click=changer_page, args=(None,))
    st.stop()

st.markdown('<div class="navbar"><a href="/" aria-label="Accueil"><img src="/app/static/brain-council-ai-logo.png" alt="Logo BRAIN COUNCIL AI" style="width:116px;height:74px;object-fit:contain"></a><nav class="navlinks" aria-label="Navigation principale"><a href="#accueil">Accueil</a><a href="#equipe">\u00c9quipe</a><a href="#apropos">\u00c0 propos</a><a href="#fonctionnalites">Fonctionnalit\u00e9s</a><a href="#contact">Contact</a></nav></div>',unsafe_allow_html=True)

with st.form("catalog_search", clear_on_submit=False):
    _q = st.text_input("Rechercher dans les sections et modèles", placeholder="Rechercher...", label_visibility="collapsed", key="catalog_search_query")
    _go = st.form_submit_button("", icon=":material/search:")
if _go:
    from landing_components import search_sections
    _results = search_sections(_q, inventory())
    st.session_state.catalog_search_results = _results
    st.session_state.catalog_search_term = _q.strip()
if st.session_state.get("catalog_search_term"):
    _term = st.session_state.catalog_search_term
    _results = st.session_state.get("catalog_search_results", [])
    st.subheader(f"Résultats pour : {_term}")
    if _results:
        for _item in _results:
            st.markdown(f"[**{_item['title']}**]({_item['href']}) — {_item['description']}")
    else:
        st.info("Aucun résultat dans les sections ou modèles disponibles.")
st.markdown('<div id="accueil" aria-label="Accueil"></div>', unsafe_allow_html=True)
render_embedded_html("""<style>html,body{margin:0;background:transparent;color:#F5F2EC;font-family:system-ui;overflow:hidden}.hero{position:relative;min-height:560px;display:grid;grid-template-columns:1.05fr .95fr;align-items:center;gap:24px;padding:28px 18px}.hero h1{font-size:clamp(44px,6vw,82px);line-height:.94;letter-spacing:-.055em;margin:14px 0;color:#F5F2EC}.hero h2{font-size:clamp(20px,2.4vw,30px);line-height:1.25;color:#F5F2EC}.hero p{font-size:16px;line-height:1.65;color:#DCE3E9}.eyebrow{font-size:12px;letter-spacing:.16em;text-transform:uppercase;color:#C5A17E}.btn{display:inline-block;text-decoration:none;border-radius:999px;padding:13px 19px;margin:8px 8px 0 0;font-weight:650}.primary{background:#C5A17E;color:#202B40}.secondary{background:#B39BAF;color:#202B40}canvas{width:100%;height:500px;display:block;touch-action:pan-y;position:relative;z-index:1}@media(max-width:760px){.hero{grid-template-columns:1fr;gap:0;padding:15px}.hero h1{font-size:52px}canvas{height:340px}}</style><div id="accueil" class="hero"><div><div class="eyebrow">Recherche · Imagerie · Données moléculaires</div><h1>BRAIN<br>COUNCIL AI</h1><h2>L’intelligence artificielle au service de l’analyse cérébrale.</h2><p>Explorez les données cérébrales en reliant imagerie médicale, biomarqueurs moléculaires et modèles d’apprentissage, dans un environnement conçu pour l’analyse scientifique.</p><p>Outil de recherche et d'aide à l’analyse; ne constitue pas un diagnostic médical.</p><script>(()=>{const root=document.currentScript.closest(".hero"),target=root&&root.querySelector(".primary");if(!root||!target||matchMedia("(prefers-reduced-motion: reduce)").matches)return;const cursor=document.createElement("span");cursor.setAttribute("aria-hidden","true");cursor.style.cssText="position:absolute;left:0;top:0;z-index:6;width:26px;height:32px;pointer-events:none;filter:drop-shadow(0 2px 3px #0008)";cursor.innerHTML="<svg viewBox=\\"0 0 24 30\\" width=\\"26\\" height=\\"32\\"><path d=\\"M2 2v22l6-6 4 10 4-2-4-9h9z\\" fill=\\"#F5F2EC\\" stroke=\\"#202B40\\" stroke-width=\\"1.6\\"/></svg>";root.append(cursor);const a=root.getBoundingClientRect(),b=target.getBoundingClientRect(),x0=a.width*.88,y0=a.height*.72,x1=b.left-a.left+b.width*.6,y1=b.top-a.top+b.height*.55;const start="translate("+x0+"px,"+y0+"px)",end="translate("+x1+"px,"+y1+"px)";cursor.animate([{transform:start},{transform:end,offset:.78},{transform:end+" scale(.82)",offset:.9},{transform:end+" scale(1)"}],{duration:2300,easing:"cubic-bezier(.2,.7,.25,1)"});target.animate([{transform:"scale(1)"},{transform:"scale(.97)",offset:.8},{transform:"scale(1)"}],{duration:2300,easing:"ease-out"});setTimeout(()=>cursor.remove(),2500)})();</script></div><canvas id="brain" aria-label="Cerveau anatomique humain 3D"></canvas></div><script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.186.0/build/three.module.js","three/addons/":"https://cdn.jsdelivr.net/npm/three@0.186.0/examples/jsm/"}}</script><script type="module">
import * as THREE from 'three';import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const canvas=document.querySelector('#brain'),scene=new THREE.Scene(),camera=new THREE.PerspectiveCamera(35,canvas.clientWidth/canvas.clientHeight,.1,100);camera.position.set(0,0,5.1);
const renderer=new THREE.WebGLRenderer({canvas,alpha:true,antialias:true});renderer.setPixelRatio(Math.min(devicePixelRatio,1.5));renderer.setSize(canvas.clientWidth,canvas.clientHeight,false);
scene.add(new THREE.AmbientLight(0xffffff,2.1));const key=new THREE.DirectionalLight(0x0594d0,3);key.position.set(2,3,4);scene.add(key);const warm=new THREE.PointLight(0x9ac8eb,42,5,1.7);warm.position.set(0,0,0.2);scene.add(warm);const rim=new THREE.PointLight(0x007198,30,8);rim.position.set(2,1,-2);scene.add(rim);renderer.shadowMap.enabled=true;
const group=new THREE.Group();scene.add(group);let model;
new GLTFLoader().load('/app/static/anatomical-human-brain.glb',g=>{model=g.scene;model.traverse(o=>{if(o.isMesh){o.castShadow=true;o.receiveShadow=true;const ms=Array.isArray(o.material)?o.material:[o.material];ms.forEach(m=>{if(m.color)m.color.set(0x9ac8eb);if(m.roughness!==undefined)m.roughness=.58;if(m.metalness!==undefined)m.metalness=.08;if(m.emissive){m.emissive.set(0x0594d0);m.emissiveIntensity=.16}m.needsUpdate=true})}});const box=new THREE.Box3().setFromObject(model),size=box.getSize(new THREE.Vector3()),center=box.getCenter(new THREE.Vector3());model.position.sub(center);model.scale.setScalar(2.55/Math.max(size.x,size.y,size.z));model.rotation.x=-.14;group.add(model)},undefined,e=>console.error('GLB load failed',e));
const nodes=[];for(let i=0;i<54;i++){const ring=i%3,angle=(i/3)*Math.PI*2/18,tilt=(ring-1)*.18,r=1.62+ring*.15;nodes.push(new THREE.Vector3(r*Math.cos(angle),r*Math.sin(angle)*.72+tilt,r*Math.sin(angle)*.48))}
const lineMat=new THREE.LineBasicMaterial({color:0x0594d0,transparent:true,opacity:.32});for(let i=0;i<nodes.length;i++)for(let j=i+1;j<nodes.length;j++)if(nodes[i].distanceTo(nodes[j])<.8){const geo=new THREE.BufferGeometry().setFromPoints([nodes[i],nodes[j]]);group.add(new THREE.Line(geo,lineMat))}
const dots=new THREE.BufferGeometry().setFromPoints(nodes);group.add(new THREE.Points(dots,new THREE.PointsMaterial({color:0x9ac8eb,size:.045,transparent:true,opacity:.9})));
const particles=nodes.slice(0,14).map((v,i)=>{const m=new THREE.Mesh(new THREE.SphereGeometry(.025,8,8),new THREE.MeshBasicMaterial({color:0x9ac8eb}));group.add(m);return {m,i}});let mouseX=0,mouseY=0;canvas.addEventListener('pointermove',e=>{const r=canvas.getBoundingClientRect();mouseX=(e.clientX-r.left)/r.width-.5;mouseY=(e.clientY-r.top)/r.height-.5});
const reduce=matchMedia('(prefers-reduced-motion: reduce)').matches;let frame=0;function animate(){if(!reduce){frame+=.008;group.rotation.y+=(mouseX*.24+Math.sin(frame)*.08-group.rotation.y)*.025;group.rotation.x+=(mouseY*.12+Math.sin(frame*.7)*.03-group.rotation.x)*.025;group.position.y=Math.sin(frame*1.4)*.045;warm.intensity=34+Math.sin(frame*2)*13;rim.intensity=24+Math.sin(frame*1.2)*6;particles.forEach((p,k)=>{const a=nodes[p.i],b=nodes[(p.i+7)%nodes.length],t=(frame*.35+k/14)%1;p.m.position.lerpVectors(a,b,t)})}renderer.render(scene,camera);requestAnimationFrame(animate)}animate();new ResizeObserver(()=>{let w=canvas.clientWidth,h=canvas.clientHeight;camera.aspect=w/h;camera.updateProjectionMatrix();renderer.setSize(w,h,false)}).observe(canvas);
</script>""",height=610)
def ouvrir_page(page):
    st.query_params["page"] = page

st.markdown("""<style>
.st-key-hero_actions{margin-top:-110px;padding-left:18px;position:relative;z-index:5}
.st-key-hero_actions button{border:0;border-radius:999px;padding:.8rem 1.35rem;color:#FFFFFF!important}
.st-key-hero_actions button p{font-weight:700}
.st-key-top_login button{background:#0594D0!important;color:#FFFFFF!important}
.st-key-top_register button{background:#007198!important;color:#FFFFFF!important}
.st-key-hero_actions button:hover{filter:brightness(1.08);transform:translateY(-2px)}
@media(max-width:760px){.st-key-hero_actions{margin-top:0}}
</style>""", unsafe_allow_html=True)

with st.container(horizontal=True, gap="small", key="hero_actions"):
    st.button("Se connecter", key="top_login", on_click=ouvrir_page, args=("login",))
    st.button("Créer un compte", key="top_register", on_click=ouvrir_page, args=("register",))
from landing_components import render_project_carousel, render_feature_ticker
st.markdown('<div id="fonctionnalites" aria-label="Fonctionnalités"></div>', unsafe_allow_html=True)
render_project_carousel(render_embedded_html)
render_feature_ticker(render_embedded_html)

st.markdown('<section id="apropos" class="section"><div class="eyebrow">À propos du projet</div><h2>Relier les modalités, documenter les limites.</h2><p class="lead">BRAIN COUNCIL AI est un prototype de recherche qui rassemble des outils d’exploration de l’imagerie cérébrale et des biomarqueurs. L’application s’appuie sur Python et Streamlit; les artefacts disponibles incluent des modèles tabulaires TCGA et des checkpoints CNN 2D/3D. Une modalité n’est activée que lorsque ses entrées et son prétraitement sont établis.</p><p>Les résultats de modèles ne constituent pas des conseils médicaux.</p></section>',unsafe_allow_html=True)
st.markdown("""<section id="equipe" class="section"><div class="eyebrow">\u00c9quipe projet</div><h2>Des responsabilit\u00e9s scientifiques et techniques distinctes.</h2><div class="footgrid"><div><b>Medical Data Engineer</b><p>Dataset, manifeste, contr\u00f4le qualit\u00e9, pr\u00e9traitement et splits patient-level.</p></div><div><b>Deep Learning Engineer</b><p>U-Net 2D/3D, pertes, entra\u00eenement Colab et checkpoints.</p></div><div><b>Evaluation &amp; Application Engineer</b><p>M\u00e9triques, visualisations, comparaison, Streamlit et documentation.</p></div></div></section>""",unsafe_allow_html=True)
st.markdown('<section id="contact" class="section"><div class="eyebrow">Échange</div><h2>Parlons de votre projet</h2><p>Une question, une suggestion ou une demande d’information ?</p></section>',unsafe_allow_html=True)
with st.form(key="public_contact"):
    nm=st.text_input("Nom complet"); em=st.text_input("Adresse e-mail"); sub=st.text_input("Sujet"); message=st.text_area("Message")
    if st.form_submit_button("Envoyer le message"):
        import re
        if not all((nm,em,sub,message)) or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+",em):st.error("Champs requis; vérifiez votre adresse e-mail.")
        else:add_message(nm,em,sub,message);st.success("Votre message a été enregistré.")
import os,html
contact_email=os.getenv("BRAIN_COUNCIL_EMAIL","").strip()
social_config=[("LinkedIn","BRAIN_COUNCIL_LINKEDIN","in"),("Facebook","BRAIN_COUNCIL_FACEBOOK","f"),("Instagram","BRAIN_COUNCIL_INSTAGRAM","ig"),("GitHub","BRAIN_COUNCIL_GITHUB","gh")]
social_links=[]
for label,environment,badge in social_config:
    url=os.getenv(environment,"").strip()
    if url.startswith(("https://","http://")):
        social_links.append(f'<a class="social-link" href="{html.escape(url,quote=True)}" target="_blank" rel="noopener noreferrer" aria-label="{label}"><span aria-hidden="true">{badge}</span>{label}</a>')
email_html=f'<a class="social-link" href="mailto:{html.escape(contact_email,quote=True)}" aria-label="E-mail"><span aria-hidden="true">@</span>{html.escape(contact_email)}</a>' if contact_email else '<span>Contact \u00e0 configurer</span>'
social_html=" ".join(social_links) if social_links else "R\u00e9seaux \u00e0 configurer"
st.markdown(f"""<style>.social-link{{display:inline-flex;align-items:center;gap:.45rem;margin:.3rem .6rem .3rem 0;color:#FFFFFF!important;text-decoration:none}}.social-link span{{display:inline-grid;place-items:center;width:27px;height:27px;border:1px solid #A6AFC6;border-radius:50%;font-size:.72rem;font-weight:700}}</style><footer class="section footer"><div class="brand"><img src="/app/static/brain-council-ai-logo.png" alt="Logo BRAIN COUNCIL AI"></div>
<div class="footgrid"><div><b>Pr\u00e9sentation</b><p>Plateforme de recherche pour l'exploration des donn\u00e9es c\u00e9r\u00e9brales.</p><b>Navigation</b><p><a href="#accueil">Accueil</a><br><a href="#apropos">\u00c0 propos</a><br><a href="#fonctionnalites">Fonctionnalit\u00e9s</a><br><a href="#contact">Contact</a></p></div>
<div><b>Plateforme</b><p>IRM 2D et IRM 3D<br>Biomarqueurs TCGA<br>Fusion multimodale<br>Assistant IA</p></div>
<div><b>Contact et r\u00e9seaux</b><p>{email_html}<br>{social_html}</p></div>
<div><b>Informations</b><p><a href="#confidentialite">Confidentialit\u00e9</a><br><a href="#cookies">Cookies</a><br><a href="#conditions">Conditions d'utilisation</a></p></div></div>
<p id="confidentialite">Confidentialit\u00e9 : les messages de contact sont stock\u00e9s localement dans la base SQLite.</p><p id="cookies">Cette application n'ajoute pas de cookie marketing.</p><p id="conditions">Prototype de recherche ; ne constitue pas un dispositif m\u00e9dical.</p><small>\u00a9 2026 BRAIN COUNCIL AI</small></footer>""", unsafe_allow_html=True)

st.markdown(
    """<style>
.st-key-public_chat_popover{position:fixed;right:24px;bottom:22px;z-index:1000}
.st-key-public_chat_popover [data-testid="stPopoverButton"]{display:grid!important;place-items:center!important;width:58px!important;height:58px!important;min-width:58px!important;min-height:58px!important;padding:0!important;border:0!important;border-radius:50%!important;background:#007198!important;color:#fff!important;box-shadow:0 10px 28px #202B4038!important;transition:transform .2s ease,box-shadow .2s ease,background-color .2s ease}
.st-key-public_chat_popover [data-testid="stPopoverButton"] p{position:absolute!important;width:1px!important;height:1px!important;margin:-1px!important;padding:0!important;overflow:hidden!important;clip:rect(0,0,0,0)!important;white-space:nowrap!important;border:0!important}
.st-key-public_chat_popover [data-testid="stPopoverButton"]>div{justify-content:center!important;gap:0!important}
.st-key-public_chat_popover [data-testid="stPopoverButton"]>div>div:last-child{display:none!important}
.st-key-public_chat_popover [data-testid="stPopoverButton"]:hover{transform:translateY(-2px) scale(1.04);background:#006585!important;box-shadow:0 14px 34px #202B4050!important}
.st-key-public_chat_popover [data-testid="stPopoverButton"]:active{transform:scale(.96)}
.st-key-public_chat_popover [data-testid="stPopoverButton"]:focus-visible{outline:3px solid #8DD7E6!important;outline-offset:3px}
body:has(.st-key-public_chat_popover button[aria-expanded="true"]) [data-testid="stPopoverBody"]{display:flex!important;flex-direction:column!important;overflow:hidden!important;box-sizing:border-box!important;width:min(420px,calc(100vw - 28px))!important;max-width:none!important;height:min(650px,calc(100dvh - 100px))!important;max-height:min(650px,calc(100dvh - 100px))!important;padding:1rem!important;border-radius:22px!important;border:1px solid #DCE7EB!important;background:#F7FAFB!important;box-shadow:0 24px 70px #202B4038!important}
body:has(.st-key-public_chat_popover button[aria-expanded="true"]) [data-testid="stPopoverBody"]>[data-testid="stVerticalBlock"]{display:flex!important;flex:1 1 auto!important;flex-direction:column!important;gap:.45rem!important;height:100%!important;min-height:0!important;overflow:hidden!important}
body:has(.st-key-public_chat_popover button[aria-expanded="true"]) [data-testid="stPopoverBody"]>[data-testid="stVerticalBlock"]>*:not(:has(.st-key-public_chat_history)){flex:0 0 auto!important;min-height:0!important}
body:has(.st-key-public_chat_popover button[aria-expanded="true"]) [data-testid="stPopoverBody"]>[data-testid="stVerticalBlock"]>[data-testid="stLayoutWrapper"]:has(.st-key-public_chat_history){flex:1 1 0!important;min-height:0!important;overflow:hidden!important}
.public-chat-header{display:flex;align-items:center;gap:.65rem;min-width:0;padding:.1rem 0}
.public-chat-mark{display:grid;place-items:center;flex:0 0 34px;height:34px;border-radius:11px;background:#E8F2F4;color:#007198}
.public-chat-mark .material-symbols-rounded{font-size:19px}
.public-chat-title{font-size:.94rem;font-weight:650;line-height:1.25;color:#263746}
.public-chat-description{margin-top:.16rem;font-size:.73rem;line-height:1.35;color:#61727D}
.public-chat-status{display:flex;align-items:center;gap:.35rem;margin-top:.3rem;font-size:.67rem;color:#687982}
.public-chat-status-dot{width:6px;height:6px;border-radius:50%;background:#579A88}
.st-key-public_chat_history{height:100%!important;min-height:0!important;overflow-x:hidden!important;overflow-y:auto!important;overscroll-behavior:contain;background:transparent;border:0;border-radius:0;padding:.1rem .05rem}
.st-key-public_chat_history [data-testid="stChatMessage"]{background:transparent!important;border:0!important;margin:.6rem 0!important;padding:0!important;gap:.45rem!important}
.st-key-public_chat_history [data-testid^="chatAvatarIcon"]{width:22px!important;height:22px!important;min-width:22px!important;font-size:.78rem!important;color:#53717B!important;background:transparent!important}
.st-key-public_chat_history [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]){flex-direction:row-reverse!important}
.st-key-public_chat_history [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) [data-testid="stChatMessageContent"]{background:#007198!important;border:0!important;border-radius:16px 16px 4px 16px!important;color:#fff!important;padding:.58rem .8rem!important;margin-left:auto!important;max-width:82%!important;width:fit-content!important}
.st-key-public_chat_history [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) [data-testid="stChatMessageContent"] p{color:#fff!important}
.st-key-public_chat_history [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) [data-testid="stChatMessageContent"]{background:#F1F5F6!important;border:0!important;border-radius:4px 15px 15px 15px!important;color:#30424B!important;padding:.62rem .8rem!important;max-width:94%!important;width:fit-content!important;box-shadow:none!important}
.st-key-public_chat_history [data-testid="stChatMessageContent"]{font-size:.86rem;line-height:1.55}
.st-key-public_chat_history [data-testid="stChatMessageContent"] p:last-child{margin-bottom:0}
.st-key-public_chat_history [data-testid="stChatMessageContent"] h1,.st-key-public_chat_history [data-testid="stChatMessageContent"] h2,.st-key-public_chat_history [data-testid="stChatMessageContent"] h3{font-size:1rem;line-height:1.35;margin:.2rem 0 .5rem}
.public-chat-empty{max-width:340px;margin:1.2rem auto .5rem;padding:.35rem .2rem;text-align:center;color:#53656E;font-size:.85rem;line-height:1.55}
.public-chat-empty-title{margin:0 0 .3rem;color:#263746;font-size:1rem;font-weight:620}
body:has(.st-key-public_chat_popover button[aria-expanded="true"]) [data-testid="stPopoverBody"] [data-testid="stForm"]{border:1px solid #D4E0E4;border-radius:18px;background:#fff;padding:.35rem;box-shadow:none;transition:border-color .15s ease,box-shadow .15s ease}
body:has(.st-key-public_chat_popover button[aria-expanded="true"]) [data-testid="stPopoverBody"] [data-testid="stForm"]:focus-within{border-color:#82B6C2;box-shadow:0 0 0 3px #00719812}
body:has(.st-key-public_chat_popover button[aria-expanded="true"]) [data-testid="stPopoverBody"] [data-testid="stForm"] input{border:0!important;box-shadow:none!important;background:transparent!important;font-size:.87rem!important}
body:has(.st-key-public_chat_popover button[aria-expanded="true"]) [data-testid="stPopoverBody"] [data-testid="stForm"] button{display:grid!important;place-items:center!important;width:38px!important;height:38px!important;min-height:38px!important;min-width:38px!important;padding:0!important;border:0;border-radius:50%;background:#007198;color:#fff}
body:has(.st-key-public_chat_popover button[aria-expanded="true"]) [data-testid="stPopoverBody"] [data-testid="stForm"] button p{position:absolute!important;width:1px!important;height:1px!important;margin:-1px!important;padding:0!important;overflow:hidden!important;clip:rect(0,0,0,0)!important;white-space:nowrap!important;border:0!important}
body:has(.st-key-public_chat_popover button[aria-expanded="true"]) .st-key-public_chat_new button,body:has(.st-key-public_chat_popover button[aria-expanded="true"]) .st-key-close_public_chat button{width:34px!important;height:34px!important;min-width:34px!important;min-height:34px!important;padding:0!important;border:0;border-radius:50%;background:transparent;color:#60737C}
body:has(.st-key-public_chat_popover button[aria-expanded="true"]) .st-key-public_chat_new button p,body:has(.st-key-public_chat_popover button[aria-expanded="true"]) .st-key-close_public_chat button p{position:absolute!important;width:1px!important;height:1px!important;margin:-1px!important;padding:0!important;overflow:hidden!important;clip:rect(0,0,0,0)!important;white-space:nowrap!important;border:0!important}
body:has(.st-key-public_chat_popover button[aria-expanded="true"]) .st-key-public_chat_new button:hover,body:has(.st-key-public_chat_popover button[aria-expanded="true"]) .st-key-close_public_chat button:hover{background:#E8F2F4;color:#007198}
body:has(.st-key-public_chat_popover button[aria-expanded="true"]) [data-testid="stPopoverBody"] .st-key-public_chat_suggestions [role="radiogroup"]{display:flex!important;flex-wrap:wrap!important;gap:.4rem!important}
body:has(.st-key-public_chat_popover button[aria-expanded="true"]) [data-testid="stPopoverBody"] .st-key-public_chat_suggestions [role="radio"]{flex:0 1 calc(50% - .2rem)!important;width:calc(50% - .2rem)!important;min-width:0!important;min-height:32px!important;height:auto!important;padding:.36rem .55rem!important;border:1px solid #DAE5E8!important;border-radius:10px!important;background:#F5F8F9!important;color:#405862!important;font-size:.74rem!important;font-weight:500!important;line-height:1.35!important;text-align:left!important;white-space:normal!important;transition:background-color .14s ease,border-color .14s ease,color .14s ease}
body:has(.st-key-public_chat_popover button[aria-expanded="true"]) [data-testid="stPopoverBody"] .st-key-public_chat_suggestions [role="radio"]:hover{background:#EAF3F5!important;border-color:#8CB9C3!important;color:#174A5A!important}
body:has(.st-key-public_chat_popover button[aria-expanded="true"]) [data-testid="stPopoverBody"] .st-key-public_chat_suggestions [role="radio"][aria-checked="true"]{background:#E4F0F2!important;border-color:#8CB9C3!important;color:#174A5A!important}
@media(max-width:600px){.st-key-public_chat_popover{right:12px;bottom:12px}body:has(.st-key-public_chat_popover button[aria-expanded="true"]) [data-testid="stPopoverBody"]{width:calc(100vw - 24px)!important;padding:.8rem!important}.st-key-public_chat_popover [data-testid="stPopoverButton"]{width:50px!important;height:50px!important;min-width:50px!important;min-height:50px!important}}
@media(max-height:600px){.public-chat-header{padding-bottom:.1rem}.public-chat-mark{flex-basis:30px;height:30px}.public-chat-description,.public-chat-status{display:none}body:has(.st-key-public_chat_popover button[aria-expanded="true"]) [data-testid="stPopoverBody"]{height:calc(100dvh - 100px)!important;max-height:calc(100dvh - 100px)!important;padding:.55rem!important}body:has(.st-key-public_chat_popover button[aria-expanded="true"]) [data-testid="stPopoverBody"] [data-testid="stHorizontalBlock"]{flex-direction:row!important;flex-wrap:nowrap!important}body:has(.st-key-public_chat_popover button[aria-expanded="true"]) [data-testid="stPopoverBody"] .st-key-public_chat_new button,body:has(.st-key-public_chat_popover button[aria-expanded="true"]) [data-testid="stPopoverBody"] .st-key-close_public_chat button{width:34px!important;height:34px!important;min-width:34px!important;min-height:34px!important;padding:0!important}}
@media(max-height:500px){.public-chat-empty{display:none}}
@media(prefers-reduced-motion:reduce){.st-key-public_chat_popover [data-testid="stPopoverButton"],.st-key-public_chat_popover [data-testid="stPopoverButton"]:hover,body:has(.st-key-public_chat_popover button[aria-expanded="true"]) [data-testid="stPopoverBody"] .st-key-public_chat_suggestions [role="radio"]{transition:none!important;transform:none!important}}
</style>""",
    unsafe_allow_html=True,
)

st.session_state.setdefault("public_chat", [])
st.session_state.setdefault("public_chat_error", None)
_PUBLIC_CHAT_SUGGESTIONS = [
    "Quels sont les datasets disponibles ?",
    "Quelle est la différence entre IRM 2D et IRM 3D ?",
    "Comment fonctionne la fusion multimodale ?",
    "Explique-moi les résultats de l'analyse.",
]


def _close_public_chat():
    st.session_state["public_chat_popover"] = False


def _new_public_chat():
    st.session_state.public_chat = []
    st.session_state.public_chat_error = None


def _send_public_chat_message(question: str):
    from datetime import datetime

    from brain_tumor_ai.services.ollama import ask

    question = question.strip()
    if not question:
        return
    st.session_state.public_chat_error = None
    st.session_state.public_chat.append(
        {"role": "user", "content": question, "time": datetime.now().astimezone().strftime("%H:%M")}
    )
    system = (
        "Tu es l'assistant de présentation de BRAIN COUNCIL AI. Explique uniquement les fonctionnalités documentées : prototype Streamlit, exploration IRM 2D/3D, biomarqueurs TCGA, checkpoints dont la compatibilité doit être vérifiée, et Ollama. "
        "Ne donne pas de diagnostic ni de conseil médical. N'invente aucun résultat, performance ou capacité. Si une information manque, dis-le."
    )
    transcript = system + "\n" + "\n".join(
        ("Utilisateur : " if item["role"] == "user" else "Assistant : ") + item["content"]
        for item in st.session_state.public_chat[-24:]
    )
    try:
        with st.chat_message("assistant"):
            with st.spinner("BrainTumor AI prépare une réponse avec Ollama..."):
                answer = ask(transcript)
            st.markdown(answer)
        st.session_state.public_chat.append(
            {"role": "assistant", "content": answer, "time": datetime.now().astimezone().strftime("%H:%M")}
        )
    except RuntimeError as error:
        st.session_state.public_chat_error = str(error)


with st.popover("BrainTumor AI", icon=":material/forum:", key="public_chat_popover", on_change="rerun") as chat_popover:
    if chat_popover.open:
        header_col, new_chat_col, close_col = st.columns(
            [8, 1, 1], vertical_alignment="center", gap="small"
        )
        with header_col:
            st.markdown(
                """<div class="public-chat-header">
<div class="public-chat-mark" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M19.5 10.8a7.5 7.5 0 0 0-14.9-1.2A5.2 5.2 0 0 0 6 19.8h7.6a5.9 5.9 0 0 0 5.9-5.9v-3.1Z"/><path d="M12 7.5v9M8.2 12h7.6"/></svg></div>
<div><div class="public-chat-title">BrainTumor AI Assistant</div>
<div class="public-chat-description">Assistant intelligent d'analyse cérébrale</div>
<div class="public-chat-status"><span class="public-chat-status-dot"></span>Ollama local</div></div>
</div>""",
                unsafe_allow_html=True,
            )
        with new_chat_col:
            st.button(
                "",
                icon=":material/add:",
                help="Nouvelle conversation",
                key="public_chat_new",
                on_click=_new_public_chat,
            )
        with close_col:
            st.button(
                "",
                icon=":material/close:",
                help="Fermer l'assistant",
                key="close_public_chat",
                on_click=_close_public_chat,
            )
        with st.container(key="public_chat_history", border=False):
            if not st.session_state.public_chat:
                st.markdown(
                    """<div class="public-chat-empty">
<div class="public-chat-empty-title">Bonjour ! Je suis votre assistant BrainTumor.</div>
<div>Je peux vous aider à explorer les datasets, comprendre les modalités d'imagerie et consulter les informations disponibles dans le projet.</div>
</div>""",
                    unsafe_allow_html=True,
                )
            for item in st.session_state.public_chat:
                with st.chat_message(item["role"]):
                    st.markdown(item["content"])
                    if item.get("time"):
                        st.caption(item["time"])
        st.html(
            "<script>requestAnimationFrame(()=>{const box=document.querySelector('.st-key-public_chat_history');if(box)box.scrollTop=box.scrollHeight;});</script>",
            unsafe_allow_javascript=True,
        )
        if st.session_state.public_chat_error:
            st.error("Ollama ne répond pas : " + st.session_state.public_chat_error)
        if not st.session_state.public_chat:
            suggestion = st.pills(
                "Questions suggérées",
                _PUBLIC_CHAT_SUGGESTIONS,
                key="public_chat_suggestions",
                label_visibility="collapsed",
                wrap=True,
            )
            if suggestion:
                _send_public_chat_message(suggestion)
                st.rerun()
        with st.form("landing_ollama_chat", clear_on_submit=True):
            prompt = st.text_input(
                "Votre message au chatbot",
                placeholder="Écrivez votre question...",
                label_visibility="collapsed",
                key="public_chat_prompt",
                max_chars=2000,
            )
            sent = st.form_submit_button("Envoyer", icon=":material/send:", width="stretch")
        if sent and prompt.strip():
            _send_public_chat_message(prompt)
            st.rerun()
