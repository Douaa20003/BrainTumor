"""Corrige app/streamlit_app.py. A lancer depuis la racine du projet : python corriger_app.py"""
import re
from pathlib import Path

APP = Path("app/streamlit_app.py")
src = original = APP.read_text(encoding="utf-8-sig")
if "def go_to(" in src:
    raise SystemExit("Le fichier est deja corrige.")


def remplacer(ancien, nouveau, nom):
    global src
    if ancien in src:
        src = src.replace(ancien, nouveau, 1)
        print("OK      ", nom)
    else:
        print("ABSENT  ", nom)


# 1. Navbar cliquable (le header Streamlit passait par-dessus)
CSS = """
header[data-testid="stHeader"]{pointer-events:none}
header[data-testid="stHeader"] button,header[data-testid="stHeader"] a{pointer-events:auto}
.navbar{z-index:999995!important}
div[data-testid="stForm"]:has(input[placeholder="Rechercher..."]){z-index:999996!important}
"""
remplacer("</style>", CSS + "</style>", "CSS navbar")
remplacer('<a href="/" aria-label="Accueil">', '<a href="/" target="_self" aria-label="Accueil">', "lien logo")

# 2. Fonction de navigation
remplacer("\ninit_db()\n", '\ndef go_to(page):\n    st.query_params["page"] = page\n\ninit_db()\n', "go_to")

# 3. Accueil : boutons Streamlit a gauche, cerveau 3D a droite
debut = src.find('render_embedded_html("""<style>html,body')
fin = src.find('""",height=610)', debut)
if debut >= 0 and fin >= 0:
    bloc = src[debut:fin]
    style = bloc[len('render_embedded_html("""'):bloc.index("</style>") + len("</style>")]
    canvas = bloc[bloc.index('<canvas id="brain"'):bloc.index("</canvas>") + len("</canvas>")]
    scripts = bloc[bloc.index('<script type="importmap">'):]
    accueil = '''col_text, col_brain = st.columns([1.05, .95], vertical_alignment="center")
with col_text:
    st.markdown("""<div style="color:#C5A17E;letter-spacing:.16em;font-size:.76rem">RECHERCHE · IMAGERIE · DONNÉES MOLÉCULAIRES</div>
<h1 style="font-size:clamp(3rem,6vw,5rem);line-height:.95;color:#F5F2EC">BRAIN<br>COUNCIL AI</h1>
<h3 style="color:#F5F2EC">L’intelligence artificielle au service de l’analyse cérébrale.</h3>
<p style="color:#DCE3E9">Explorez les données cérébrales en reliant imagerie médicale, biomarqueurs moléculaires et modèles d’apprentissage.</p>
<p style="color:#DCE3E9">Outil de recherche ; ne constitue pas un diagnostic médical.</p>""", unsafe_allow_html=True)
    b1, b2 = st.columns(2)
    b1.button("Se connecter", type="primary", width="stretch", on_click=go_to, args=("login",))
    b2.button("Créer un compte", width="stretch", on_click=go_to, args=("register",))
with col_brain:
    render_embedded_html("""'''
    src = src[:debut] + accueil + style + canvas + scripts + '""",height=520)' + src[fin + len('""",height=610)'):]
    print("OK       boutons d'accueil")
else:
    print("ABSENT   boutons d'accueil")


# 4. Pages login / register : plus de nouvel onglet
def liens(motif, libelle, page, cle):
    global src

    def boutons(m):
        i = m.group(1)
        return (f'{i}st.button("{libelle}", key="{cle}", on_click=go_to, args=("{page}",))\n'
                f'{i}st.button("Retour à l\'accueil", key="{cle}_home", on_click=st.query_params.clear)')

    src, n = re.subn(motif, boutons, src, flags=re.M)
    print("OK      " if n else "ABSENT  ", libelle)


liens(r'^([ \t]+)st\.markdown\("\[Pas de compte.*$', "Pas de compte ? Créer un compte", "register", "vers_register")
liens(r'^([ \t]+)st\.markdown\("\[D\S*j\S* inscrit.*$', "Déjà inscrit ? Se connecter", "login", "vers_login")

# 5. Autres bugs
models = Path("src/brain_tumor_ai/services/models.py")
if models.exists() and "def tcga_predict" in models.read_text(encoding="utf-8-sig"):
    remplacer("import tcga_feature_requirements\n", "import tcga_feature_requirements, tcga_predict\n", "import tcga_predict")
else:
    print("A VERIFIER : tcga_predict introuvable dans models.py")

remplacer("d'+rs+'entrée", "d'entrée", "texte corrompu")
remplacer('["admin","chercheur","étudiant","patient"])',
          '["admin","chercheur","étudiant","patient"],index=None)', "role admin par defaut")
remplacer('set_user_role(st.session_state.user,target,role);set_user_active(st.session_state.user,target,active);st.success("Compte mis à jour.")',
          'if role is None: st.error("Choisissez un rôle.")\n                else: set_user_role(st.session_state.user,target,role);set_user_active(st.session_state.user,target,active);st.success("Compte mis à jour.")',
          "controle du role")
remplacer("answer=ask(context);",
          r'answer=ask("Ne donne ni diagnostic ni conseil médical et n\'invente aucun résultat.\n"+context);',
          "consigne assistant")

# Verification de la syntaxe avant d'ecrire
compile(src, str(APP), "exec")
APP.with_suffix(".py.bak").write_text(original, encoding="utf-8")
APP.write_text(src, encoding="utf-8")
print("Termine. Sauvegarde : app/streamlit_app.py.bak")