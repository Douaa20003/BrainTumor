from __future__ import annotations
import streamlit as st
from brain_tumor_ai.services.auth import init_db, register, authenticate
from brain_tumor_ai.services.store import add_message, recent_history, analysis_summary, add_analysis
from brain_tumor_ai.services.models import inventory

st.set_page_config(page_title="BRAIN COUNCIL AI", page_icon="🧠", layout="wide", initial_sidebar_state="collapsed")

def render_embedded_html(source, height, scrolling=False):
    if "feature-card" in source:
        alt = "Carrousel des fonctionnalités de BRAIN COUNCIL AI"
    elif "projectCarousel" in source:
        alt = "Carrousel scientifique des images et modalités du projet"
    else:
        alt = "Visualisation interactive 3D d'un cerveau anatomique"
    st.iframe(source, height=height, alt=alt)

init_db()
st.markdown("""<style>
:root{--p:#F5F2EC;--n:#202B40;--g:#7189A8;--l:#A6AFC6;--m:#B39BAF;--b:#C5A17E;--mist:#DCE3E9}
.stApp{background:radial-gradient(ellipse at 88% 18%,#B39BAF35,transparent 32%),radial-gradient(ellipse at 8% 43%,#7189A825,transparent 34%),linear-gradient(135deg,#F5F2EC,#DCE3E9 52%,#F5F2EC);background-size:180% 180%;animation:ambient 24s ease-in-out infinite;color:var(--n)}@keyframes ambient{0%,100%{background-position:0 20%}50%{background-position:100% 80%}} .block-container{max-width:1240px;padding:7rem 2rem 3rem}
header[data-testid=stHeader]{background:transparent} [data-testid=stSidebar]{background:var(--mist)}
section[data-testid=stMain] h1,section[data-testid=stMain] h2{color:var(--n)}
.hero{background:radial-gradient(ellipse at 82% 48%,#B39BAF30,transparent 37%),radial-gradient(ellipse at 10% 20%,#7189A825,transparent 42%);padding:clamp(3rem,8vw,7rem) 0 4rem;min-height:70vh;display:grid;grid-template-columns:1.05fr .95fr;align-items:center;gap:3rem}
.hero-btn{display:inline-block;text-decoration:none;padding:.85rem 1.25rem;border-radius:999px;margin:.35rem .35rem .2rem 0;font-weight:650;transition:transform .2s,box-shadow .2s}.hero-btn:hover{transform:translateY(-2px);box-shadow:0 7px 20px #202B4020}.hero-btn.primary{background:#202B40;color:#F5F2EC}.hero-btn.secondary{background:#C5A17E;color:#202B40}.hero h1{font-size:clamp(3rem,7vw,6.6rem);letter-spacing:-.065em;line-height:.94;margin:0;color:var(--n)}
.eyebrow{text-transform:uppercase;letter-spacing:.2em;color:var(--g);font-size:.76rem;font-weight:700}
.lead{font-size:1.17rem;line-height:1.7;max-width:630px;color:#43536B}
.brain-stage{min-height:420px;border-radius:48% 52% 46% 54%;background:radial-gradient(ellipse,#DCE3E9 0%,#F5F2EC 68%);display:grid;place-items:center;position:relative;overflow:hidden}
.brain-stage canvas{width:100%;height:420px}.section{padding:5rem 0;border-top:1px solid #A6AFC6}.footgrid{display:grid;grid-template-columns:repeat(4,1fr);gap:1.5rem;margin:2rem 0}.footer a{color:#202B40}.footer a:hover{color:#7189A8}@media(max-width:700px){.footgrid{grid-template-columns:repeat(2,1fr)}}.section h2{font-size:clamp(2.2rem,4vw,3.8rem);letter-spacing:-.04em}
.card{background:linear-gradient(145deg,#DCE3E9,#A6AFC630);border-top:3px solid #B39BAF;border:1px solid #A6AFC6;border-radius:18px;padding:1.5rem;min-height:190px;transition:transform .25s,box-shadow .25s}.card:hover{transform:perspective(900px) rotateY(-2deg) translateY(-5px);box-shadow:0 12px 28px #202B4018}.card .num{color:#7189A8;font-size:.8rem;letter-spacing:.14em}
.brand{display:flex;align-items:center;gap:.8rem}.nav-actions{display:flex;gap:.7rem;align-items:center}.nav-cta{background:#B39BAF;padding:.65rem 1rem;border-radius:99px;color:#202B40!important}.section,#accueil{scroll-margin-top:100px}.footer{background:#202B40;color:#F5F2EC;border-radius:22px;padding:3rem;margin-top:3rem}.footer a{color:#F5F2EC}.footer .brand img{width:96px;height:78px}.st-key-public_chat_popover{position:fixed;right:24px;bottom:22px;z-index:1000}.st-key-public_chat_popover>div>button{width:62px;height:62px;min-width:62px;border:0;border-radius:50%;background:linear-gradient(135deg,#B39BAF,#A6AFC6);box-shadow:0 10px 28px #202B4038;color:#202B40;padding:0;transition:transform .2s,box-shadow .2s}.st-key-public_chat_popover>div>button:hover{transform:translateY(-3px);box-shadow:0 14px 34px #202B4050}.st-key-public_chat_popover [data-testid="stPopoverBody"]{width:min(390px,calc(100vw - 28px));max-width:none;height:min(590px,calc(100vh - 110px));border-radius:20px;border:1px solid #A6AFC6;background:#F5F2EC;box-shadow:0 24px 70px #202B4050}.st-key-public_chat_history{background:linear-gradient(180deg,#DCE3E9,#F5F2EC);border-radius:14px;padding:.45rem}.st-key-public_chat_history [data-testid="stChatMessage"]{border-radius:15px;padding:.8rem 1rem;margin:.5rem 0}.navbar{position:fixed;left:50%;transform:translateX(-50%);width:min(1240px,calc(100% - 32px));top:10px;z-index:10;display:grid;grid-template-columns:auto 1fr;gap:1rem;align-items:center;padding:.55rem 1rem;background:#F5F2ECEB;backdrop-filter:blur(16px);border:1px solid #A6AFC655;border-radius:18px;box-shadow:0 12px 35px #202B4020}
div[data-testid="stForm"]:has(input[placeholder="Rechercher..."]){position:fixed;z-index:20;top:18px;right:max(16px,calc((100vw - 1240px)/2 + 16px));width:290px;background:transparent!important;border:0!important;padding:0!important}div[data-testid="stForm"]:has(input[placeholder="Rechercher..."]){height:52px!important;min-height:0!important;overflow:visible!important}div[data-testid="stForm"]:has(input[placeholder="Rechercher..."])>div[data-testid="stVerticalBlock"]{display:flex!important;flex-direction:row!important;align-items:flex-end!important;gap:.45rem;height:52px!important;min-height:0!important}div[data-testid="stForm"]:has(input[placeholder="Rechercher..."]) [data-testid="stElementContainer"]:has([data-testid="stTextInput"]){flex:1 1 auto;min-width:0}div[data-testid="stForm"]:has(input[placeholder="Rechercher..."]) [data-testid="stElementContainer"]:has([data-testid="stFormSubmitButton"]){flex:0 0 auto;width:auto}.navlinks{display:flex;justify-content:center;justify-self:center;width:min(100%,440px);gap:clamp(.55rem,2vw,1.5rem);font-size:.9rem;white-space:nowrap}.nav-actions{display:flex;align-items:center;gap:.45rem;white-space:nowrap}.nav-actions a{font-size:.82rem;padding:.55rem .75rem;border-radius:999px}.navbar a,.footer a{color:#202B40;text-decoration:none}.navbar a:hover{color:#7189A8}
@media(max-width:1040px){.navbar{gap:.55rem}.navlinks{width:min(100%,360px);gap:.5rem;font-size:.78rem}div[data-testid="stForm"]:has(input[placeholder="Rechercher..."]){width:190px;right:max(12px,calc((100vw - 1040px)/2 + 12px))}}@media(max-width:760px){.navbar{grid-template-columns:auto 1fr auto;gap:.35rem;padding:.35rem .55rem}.navbar img{width:72px!important;height:56px!important}.navlinks{display:none}.nav-actions{display:none}div[data-testid="stForm"]:has(input[placeholder="Rechercher..."]){top:78px;left:16px;right:16px;width:auto}div[data-testid="stForm"]:has(input[placeholder="Rechercher..."]) [data-testid="stFormSubmitButton"] button{font-size:.75rem!important;min-width:0;padding:.5rem .6rem!important}div[data-testid="stForm"]:has(input[placeholder="Rechercher..."]) [data-testid="stFormSubmitButton"] [data-testid="stIconMaterial"]{font-size:1rem!important;width:1rem!important;height:1rem!important}.hero{grid-template-columns:1fr;min-height:auto}.brain-stage{min-height:300px}.brain-stage canvas{height:300px}}
@media(prefers-reduced-motion:reduce){*,*:before,*:after{scroll-behavior:auto!important;animation:none!important;transition:none!important}}
</style>""",unsafe_allow_html=True)

if "user" not in st.session_state: st.session_state.user=None
if "auth_view" not in st.session_state: st.session_state.auth_view=False

if st.session_state.user:
    with st.sidebar:
        st.title("BRAIN COUNCIL AI")
        page=st.radio("Navigation",["Accueil","Espace analyses","Assistant","Contact"])
        st.caption(f"Connecté : {st.session_state.user}")
        if st.button("Déconnexion"): st.session_state.user=None; st.rerun()
    st.title("BRAIN COUNCIL AI · Espace utilisateur")
    if page=="Accueil":
        st.info("Prototype de recherche et d’aide à l’analyse. Ne remplace pas un avis médical.")
        st.subheader("Analyses")
        for name,description in [("IRM 2D","Checkpoint présent; pipeline à valider"),("IRM 3D","Checkpoint présent; pipeline à valider"),("Biomarqueurs TCGA","Modèles joblib disponibles"),("Fusion multimodale","Entrées à valider")]: st.markdown(f"**{name}** · {description}")
        st.subheader("Historique"); st.dataframe(recent_history(st.session_state.user),width="stretch")
    elif page=="Espace analyses":
        choice=st.selectbox("Modalité",["IRM 2D","IRM 3D","Biomarqueurs TCGA","Fusion multimodale"])
        if choice=="Biomarqueurs TCGA":
            upload=st.file_uploader("CSV avec les colonnes d’entraînement",type="csv")
            if upload:
                import pandas as pd
                from brain_tumor_ai.services.models import tcga_predict
                target=st.selectbox("Cible",["IDH","MGMT","GRADE"])
                if st.button("Analyser"):
                    try:
                        result=tcga_predict(target,pd.read_csv(upload));add_analysis(st.session_state.user,"Biomarqueurs TCGA",result);st.json(result)
                    except Exception as error: st.error(str(error))
        else: st.info("Inférence désactivée jusqu’à validation de l’architecture et du preprocessing exacts.")
    elif page=="Assistant":
        st.header("Assistant scientifique · Ollama")
        if "chat_messages" not in st.session_state:st.session_state.chat_messages=[]
        for item in st.session_state.chat_messages:st.chat_message(item["role"]).write(item["content"])
        question=st.chat_input("Écrivez votre question")
        if question:
            st.session_state.chat_messages.append({"role":"user","content":question})
            context="\n".join(("Utilisateur: " if m["role"]=="user" else "Assistant: ")+m["content"] for m in st.session_state.chat_messages)
            from brain_tumor_ai.services.ollama import ask
            with st.chat_message("assistant"):
                with st.spinner("Ollama prépare une réponse…"):
                    try:answer=ask(context);st.write(answer);st.session_state.chat_messages.append({"role":"assistant","content":answer})
                    except RuntimeError as error:st.error(str(error))
    else:
        st.subheader("Contactez-nous")
        with st.form("contact"):
            name=st.text_input("Nom complet"); email=st.text_input("Adresse e-mail"); subject=st.text_input("Sujet"); msg=st.text_area("Message")
            if st.form_submit_button("Envoyer"):
                import re
                if not all((name,email,subject,msg)) or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+",email): st.error("Vérifiez les champs et l’adresse e-mail.")
                else: add_message(name,email,subject,msg); st.success("Message enregistré.")
    st.stop()

route=st.query_params.get("page","home")
if route in {"login","register"}:
    st.markdown("""<style>.stApp{background:radial-gradient(ellipse at 18% 14%,#7189A84a,transparent 36%),radial-gradient(ellipse at 85% 86%,#B39BAF55,transparent 40%),#202B40}.block-container{max-width:1120px;padding-top:2rem}.st-key-auth_panel{background:#F5F2EC;color:#202B40;border-radius:20px;padding:1.5rem;border:1px solid #DCE3E9;box-shadow:0 20px 55px #10182735}.st-key-auth_panel [data-testid="stWidgetLabel"],.st-key-auth_panel h2,.st-key-auth_panel h3{color:#202B40!important}.st-key-auth_panel a{color:#202B40!important}@media(max-width:800px){.block-container{padding:1rem .5rem}}</style>""", unsafe_allow_html=True)
    left, right = st.columns([1, 1], gap="large", vertical_alignment="center")
    slides = [("glioblastoma-mri.jpg", "IRM illustrative de glioblastome"), ("t1-mri.png", "Exemple d'image IRM pond\u00e9r\u00e9e T1"), ("t2-mri.jpg", "Exemple d'image IRM pond\u00e9r\u00e9e T2"), ("dna-overview.png", "Illustration de biomarqueurs mol\u00e9culaires")]
    slide = st.session_state.get("auth_slide", 0) % len(slides)
    with left:
        st.markdown('<div style="background:linear-gradient(150deg,#202B40,#34425f 62%,#65566d);border-radius:20px;padding:1rem;color:#F5F2EC"><img src="/app/static/brain-council-ai-logo.png" alt="Logo BRAIN COUNCIL AI" style="width:112px;height:78px;object-fit:contain"><h2>Explorer les donn\u00e9es c\u00e9r\u00e9brales</h2><p>Imagerie, biomarqueurs et recherche r\u00e9unis dans un prototype document\u00e9.</p></div>', unsafe_allow_html=True)
        img_col, prev_col, next_col = st.columns([5, 1, 1], vertical_alignment="center")
        with img_col: st.image("app/static/images/carousel/" + slides[slide][0], caption=slides[slide][1], width="stretch")
        with prev_col:
            if st.button("", icon=":material/chevron_left:", key="auth_slide_prev", help="Image pr\u00e9c\u00e9dente"):
                st.session_state.auth_slide = (slide - 1) % len(slides); st.rerun()
        with next_col:
            if st.button("", icon=":material/chevron_right:", key="auth_slide_next", help="Image suivante"):
                st.session_state.auth_slide = (slide + 1) % len(slides); st.rerun()
        st.caption(f"{slide + 1} / {len(slides)} \u00b7 Illustrations scientifiques, aucune donn\u00e9e patient")
    with right:
        with st.container(key="auth_panel"):
            auth_title = "Bienvenue" if route == "login" else "Cr\u00e9er un compte"
            st.markdown(f"## {auth_title}")
            if route == "login":
                with st.form("login_page"):
                    ident=st.text_input("Identifiant : email, nom d'utilisateur ou t\u00e9l\u00e9phone")
                    reveal=st.checkbox("Afficher le mot de passe")
                    password=st.text_input("Mot de passe",type="default" if reveal else "password")
                    st.checkbox("Se souvenir de moi sur cet appareil",help="La session reste dans le navigateur actuel.")
                    submitted=st.form_submit_button("Se connecter", type="primary", width="stretch")
                if submitted:
                    user=authenticate(ident,password)
                    if user:st.session_state.user=user;st.query_params.clear();st.rerun()
                    else:st.error("Identifiant ou mot de passe incorrect.")
                st.caption("Mot de passe oubli\u00e9 ? Aucun flux n'est configur\u00e9; contactez l'administrateur.")
                st.markdown("[Pas de compte ? Cr\u00e9er un compte](/?page=register) \u00b7 [Retour \u00e0 l'accueil](/)")
            else:
                with st.form("register_page"):
                    first=st.text_input("Pr\u00e9nom");last=st.text_input("Nom");email=st.text_input("Email");phone=st.text_input("T\u00e9l\u00e9phone");cin=st.text_input("CIN")
                    sex=st.selectbox("Sexe",["Femme","Homme"])
                    purpose=st.selectbox("R\u00f4le",["Chercheur","\u00c9tudiant","Patient"])
                    reveal=st.checkbox("Afficher les mots de passe")
                    password=st.text_input("Mot de passe (10 caract\u00e8res minimum)",type="default" if reveal else "password")
                    confirmation=st.text_input("Confirmation du mot de passe",type="default" if reveal else "password")
                    score=sum([len(password)>=10,any(x.isupper() for x in password),any(x.islower() for x in password),any(x.isdigit() for x in password),any(not x.isalnum() for x in password)])
                    st.caption(f"Robustesse indicative : {score}/5")
                    consent=st.checkbox("J'accepte les conditions d'utilisation et la politique de confidentialit\u00e9.")
                    submitted=st.form_submit_button("Cr\u00e9er mon compte", type="primary", width="stretch")
                if submitted:
                    if not first.strip():st.error("Le pr\u00e9nom est obligatoire.")
                    elif not cin.strip():st.error("Le CIN est obligatoire.")
                    elif password!=confirmation:st.error("Les mots de passe ne correspondent pas.")
                    else:
                        try:register(last,email,password,first_name=first,phone=phone,cin=cin,sex=sex,purpose=purpose,consent=consent);st.success("Compte cr\u00e9\u00e9. Connectez-vous.")
                        except ValueError as error:st.error(str(error))
                st.markdown("[D\u00e9j\u00e0 inscrit ? Se connecter](/?page=login) \u00b7 [Retour \u00e0 l'accueil](/)")
    st.stop()

st.markdown('<div class="navbar"><a href="/" aria-label="Accueil"><img src="/app/static/brain-council-ai-logo.png" alt="Logo BRAIN COUNCIL AI" style="width:116px;height:74px;object-fit:contain"></a><nav class="navlinks" aria-label="Navigation principale"><a href="#accueil">Accueil</a><a href="#apropos">\u00c0 propos</a><a href="#fonctionnalites">Fonctionnalit\u00e9s</a><a href="#contact">Contact</a></nav></div>',unsafe_allow_html=True)

with st.form("catalog_search", clear_on_submit=False):
    _q = st.text_input("Rechercher dans les sections et modèles", placeholder="Rechercher...", label_visibility="collapsed", key="catalog_search_query")
    _go = st.form_submit_button("Rechercher", icon=":material/search:")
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
render_embedded_html("""<style>html,body{margin:0;background:transparent;color:#202B40;font-family:system-ui;overflow:hidden}.hero{min-height:560px;display:grid;grid-template-columns:1.05fr .95fr;align-items:center;gap:24px;padding:28px 18px}.hero h1{font-size:clamp(44px,6vw,82px);line-height:.94;letter-spacing:-.055em;margin:14px 0;color:#202B40}.hero h2{font-size:clamp(20px,2.4vw,30px);line-height:1.25}.hero p{font-size:16px;line-height:1.65;color:#43536B}.eyebrow{font-size:12px;letter-spacing:.16em;text-transform:uppercase;color:#7189A8}.btn{display:inline-block;text-decoration:none;border-radius:999px;padding:13px 19px;margin:8px 8px 0 0;font-weight:650}.primary{background:#202B40;color:#fff}.secondary{background:#B39BAF;color:#202B40}canvas{width:100%;height:500px;display:block;touch-action:pan-y;position:relative;z-index:1}@media(max-width:760px){.hero{grid-template-columns:1fr;gap:0;padding:15px}.hero h1{font-size:52px}canvas{height:340px}}</style><div id="accueil" class="hero"><div><div class="eyebrow">Recherche · Imagerie · Données moléculaires</div><h1>BRAIN<br>COUNCIL AI</h1><h2>L’intelligence artificielle au service de l’analyse cérébrale.</h2><p>Explorez les données cérébrales en reliant imagerie médicale, biomarqueurs moléculaires et modèles d’apprentissage, dans un environnement conçu pour l’analyse scientifique.</p><p>Outil de recherche et d'aide à l’analyse; ne constitue pas un diagnostic médical.</p><a class="btn primary" href="/?page=login" target="_top">Se connecter</a><a class="btn secondary" href="/?page=register" target="_top">Créer un compte</a></div><canvas id="brain" aria-label="Cerveau anatomique humain 3D"></canvas></div><script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.186.0/build/three.module.js","three/addons/":"https://cdn.jsdelivr.net/npm/three@0.186.0/examples/jsm/"}}</script><script type="module">
import * as THREE from 'three';import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const canvas=document.querySelector('#brain'),scene=new THREE.Scene(),camera=new THREE.PerspectiveCamera(35,canvas.clientWidth/canvas.clientHeight,.1,100);camera.position.set(0,0,5.1);
const renderer=new THREE.WebGLRenderer({canvas,alpha:true,antialias:true});renderer.setPixelRatio(Math.min(devicePixelRatio,1.5));renderer.setSize(canvas.clientWidth,canvas.clientHeight,false);
scene.add(new THREE.AmbientLight(0xffffff,2.1));const key=new THREE.DirectionalLight(0x7189a8,3);key.position.set(2,3,4);scene.add(key);const warm=new THREE.PointLight(0xffd27d,42,5,1.7);warm.position.set(0,0,0.2);scene.add(warm);const rim=new THREE.PointLight(0xb39baf,30,8);rim.position.set(2,1,-2);scene.add(rim);renderer.shadowMap.enabled=true;
const group=new THREE.Group();scene.add(group);let model;
new GLTFLoader().load('/app/static/anatomical-human-brain.glb',g=>{model=g.scene;model.traverse(o=>{if(o.isMesh){o.castShadow=true;o.receiveShadow=true;const ms=Array.isArray(o.material)?o.material:[o.material];ms.forEach(m=>{if(m.color)m.color.set(0xa6afc6);if(m.roughness!==undefined)m.roughness=.58;if(m.metalness!==undefined)m.metalness=.08;if(m.emissive){m.emissive.set(0x7189a8);m.emissiveIntensity=.16}m.needsUpdate=true})}});const box=new THREE.Box3().setFromObject(model),size=box.getSize(new THREE.Vector3()),center=box.getCenter(new THREE.Vector3());model.position.sub(center);model.scale.setScalar(2.55/Math.max(size.x,size.y,size.z));model.rotation.x=-.14;group.add(model)},undefined,e=>console.error('GLB load failed',e));
const nodes=[];for(let i=0;i<54;i++){const ring=i%3,angle=(i/3)*Math.PI*2/18,tilt=(ring-1)*.18,r=1.62+ring*.15;nodes.push(new THREE.Vector3(r*Math.cos(angle),r*Math.sin(angle)*.72+tilt,r*Math.sin(angle)*.48))}
const lineMat=new THREE.LineBasicMaterial({color:0x7189a8,transparent:true,opacity:.32});for(let i=0;i<nodes.length;i++)for(let j=i+1;j<nodes.length;j++)if(nodes[i].distanceTo(nodes[j])<.8){const geo=new THREE.BufferGeometry().setFromPoints([nodes[i],nodes[j]]);group.add(new THREE.Line(geo,lineMat))}
const dots=new THREE.BufferGeometry().setFromPoints(nodes);group.add(new THREE.Points(dots,new THREE.PointsMaterial({color:0xc5a17e,size:.045,transparent:true,opacity:.9})));
const particles=nodes.slice(0,14).map((v,i)=>{const m=new THREE.Mesh(new THREE.SphereGeometry(.025,8,8),new THREE.MeshBasicMaterial({color:0xc5a17e}));group.add(m);return {m,i}});let mouseX=0,mouseY=0;canvas.addEventListener('pointermove',e=>{const r=canvas.getBoundingClientRect();mouseX=(e.clientX-r.left)/r.width-.5;mouseY=(e.clientY-r.top)/r.height-.5});
const reduce=matchMedia('(prefers-reduced-motion: reduce)').matches;let frame=0;function animate(){if(!reduce){frame+=.008;group.rotation.y+=(mouseX*.24+Math.sin(frame)*.08-group.rotation.y)*.025;group.rotation.x+=(mouseY*.12+Math.sin(frame*.7)*.03-group.rotation.x)*.025;group.position.y=Math.sin(frame*1.4)*.045;warm.intensity=34+Math.sin(frame*2)*13;rim.intensity=24+Math.sin(frame*1.2)*6;particles.forEach((p,k)=>{const a=nodes[p.i],b=nodes[(p.i+7)%nodes.length],t=(frame*.35+k/14)%1;p.m.position.lerpVectors(a,b,t)})}renderer.render(scene,camera);requestAnimationFrame(animate)}animate();new ResizeObserver(()=>{let w=canvas.clientWidth,h=canvas.clientHeight;camera.aspect=w/h;camera.updateProjectionMatrix();renderer.setSize(w,h,false)}).observe(canvas);
</script>""",height=610)
from landing_components import render_project_carousel, render_feature_ticker
st.markdown('<div id="fonctionnalites" aria-label="Fonctionnalités"></div>', unsafe_allow_html=True)
render_project_carousel(render_embedded_html)
render_feature_ticker(render_embedded_html)

st.markdown('<section id="apropos" class="section"><div class="eyebrow">À propos du projet</div><h2>Relier les modalités, documenter les limites.</h2><p class="lead">BRAIN COUNCIL AI est un prototype de recherche qui rassemble des outils d’exploration de l’imagerie cérébrale et des biomarqueurs. L’application s’appuie sur Python et Streamlit; les artefacts disponibles incluent des modèles tabulaires TCGA et des checkpoints CNN 2D/3D. Une modalité n’est activée que lorsque ses entrées et son prétraitement sont établis.</p><p>Les résultats de modèles ne constituent pas des conseils médicaux.</p></section>',unsafe_allow_html=True)
st.markdown('<section id="contact" class="section"><div class="eyebrow">Échange</div><h2>Parlons de votre projet</h2><p>Une question, une suggestion ou une demande d’information ?</p></section>',unsafe_allow_html=True)
with st.form("public_contact"):
    nm=st.text_input("Nom complet"); em=st.text_input("Adresse e-mail"); sub=st.text_input("Sujet"); message=st.text_area("Message")
    if st.form_submit_button("Envoyer le message"):
        import re
        if not all((nm,em,sub,message)) or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+",em):st.error("Champs requis; vérifiez votre adresse e-mail.")
        else:add_message(nm,em,sub,message);st.success("Votre message a été enregistré.")
st.markdown("""<footer class="section footer"><div class="brand"><img src="/app/static/brain-council-ai-logo.png" alt="Logo BRAIN COUNCIL AI"></div>
<div class="footgrid"><div><b>Pr\u00e9sentation</b><p>Plateforme de recherche pour l'exploration des donn\u00e9es c\u00e9r\u00e9brales.</p><b>Navigation</b><p><a href="#accueil">Accueil</a><br><a href="#apropos">\u00c0 propos</a><br><a href="#fonctionnalites">Fonctionnalit\u00e9s</a><br><a href="#contact">Contact</a></p></div>
<div><b>Plateforme</b><p>IRM 2D et IRM 3D<br>Biomarqueurs TCGA<br>Fusion multimodale<br>Assistant IA</p></div>
<div><b>Contact et r\u00e9seaux</b><p>Contact \u00e0 configurer<br>R\u00e9seaux \u00e0 configurer</p></div>
<div><b>Informations</b><p><a href="#confidentialite">Confidentialit\u00e9</a><br><a href="#cookies">Cookies</a><br><a href="#conditions">Conditions d'utilisation</a></p></div></div>
<p id="confidentialite">Confidentialit\u00e9 : les messages de contact sont stock\u00e9s localement dans la base SQLite.</p><p id="cookies">Cette application n'ajoute pas de cookie marketing.</p><p id="conditions">Prototype de recherche ; ne constitue pas un dispositif m\u00e9dical.</p><small>\u00a9 2026 BRAIN COUNCIL AI</small></footer>""", unsafe_allow_html=True)

st.session_state.setdefault("public_chat", [])
st.session_state.setdefault("public_chat_error", None)
_PUBLIC_CHAT_SUGGESTIONS = [
    "Que fait Brain Council AI ?",
    "Quels formats et modalités sont documentés ?",
    "Quelles sont les limites du prototype ?",
]


def _close_public_chat():
    st.session_state["public_chat_popover"] = False


def _send_public_chat_message(question: str):
    from brain_tumor_ai.services.ollama import ask
    question = question.strip()
    if not question:
        return
    st.session_state.public_chat_error = None
    st.session_state.public_chat.append({"role": "user", "content": question})
    system = (
        "Tu es l'assistant de présentation de BRAIN COUNCIL AI. Explique uniquement les fonctionnalités documentées : prototype Streamlit, exploration IRM 2D/3D, biomarqueurs TCGA, checkpoints dont la compatibilité doit être vérifiée, et Ollama. "
        "Ne donne pas de diagnostic ni de conseil médical. N'invente aucun résultat, performance ou capacité. Si une information manque, dis-le."
    )
    transcript = system + "\n" + "\n".join(
        ("Utilisateur : " if item["role"] == "user" else "Assistant : ") + item["content"]
        for item in st.session_state.public_chat
    )
    try:
        with st.spinner("Ollama prépare une réponse..."):
            answer = ask(transcript)
        st.session_state.public_chat.append({"role": "assistant", "content": answer})
    except RuntimeError as error:
        st.session_state.public_chat_error = str(error)


with st.popover("", icon=":material/forum:", key="public_chat_popover", on_change="rerun") as chat_popover:
    if chat_popover.open:
        title_col, close_col = st.columns([5, 1], vertical_alignment="center")
        with title_col:
            st.markdown("### Brain Council AI Assistant")
            st.caption("Connecté au service Ollama configuré dans l'application.")
        with close_col:
            st.button("", icon=":material/close:", key="close_public_chat", on_click=_close_public_chat)
        with st.container(key="public_chat_history", height=300, border=False):
            if not st.session_state.public_chat:
                st.caption("Posez une question ou choisissez une suggestion.")
            for item in st.session_state.public_chat:
                with st.chat_message(item["role"]):
                    st.write(item["content"])
        st.html("<script>requestAnimationFrame(()=>{const box=document.querySelector('.st-key-public_chat_history');if(box)box.scrollTop=box.scrollHeight;});</script>", unsafe_allow_javascript=True)
        if st.session_state.public_chat_error:
            st.error("Ollama ne répond pas : " + st.session_state.public_chat_error)
        suggestion_key = f"public_chat_suggestions_{len(st.session_state.public_chat)}"
        suggestion = st.pills("Questions suggérées", _PUBLIC_CHAT_SUGGESTIONS, key=suggestion_key, label_visibility="collapsed", wrap=True)
        with st.form("landing_ollama_chat", clear_on_submit=True):
            prompt = st.text_input("Votre message au chatbot", placeholder="Écrivez votre question...", label_visibility="collapsed", key="public_chat_prompt")
            sent = st.form_submit_button("Envoyer", icon=":material/send:", width="stretch")
        if sent and prompt.strip():
            _send_public_chat_message(prompt)
            st.rerun()
        elif suggestion:
            _send_public_chat_message(suggestion)
            st.rerun()

