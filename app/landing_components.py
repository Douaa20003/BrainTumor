"""Responsive landing carousels with local imagery and media provenance."""
from __future__ import annotations

from html import escape
import unicodedata


PROJECT_SLIDES = [
    ("Le projet", "Explorer les données cérébrales", "Prototype de recherche réunissant des outils d’exploration de l’imagerie et des biomarqueurs.", "glioblastoma-mri.jpg", "IRM illustrative de glioblastome"),
    ("Imagerie", "IRM cérébrale multimodale", "Exemple externe d’IRM pondérée T1. Cette image n’est pas une donnée d’entraînement du projet.", "t1-mri.png", "Exemple externe d’IRM T1"),
    ("Contexte scientifique", "Tumeurs cérébrales", "Coupe sagittale illustrant un glioblastome. Image Commons, sans lien avec les données d’entraînement.", "glioblastoma-mri.jpg", "Glioblastome, IRM sagittale"),
    ("Imagerie", "Contraste T2", "Exemple externe d’IRM axiale T2; il ne représente pas le prétraitement des checkpoints du projet.", "t2-mri.jpg", "Exemple externe d’IRM T2"),
    ("Biologie", "Biomarqueurs moléculaires", "Les modèles tabulaires demandent leurs colonnes et encodeurs documentés; le schéma ADN est uniquement illustratif.", "dna-overview.png", "Schéma ADN de contexte"),
    ("Données", "Données omiques", "Illustration scientifique externe; elle ne représente aucun profil de patient.", "dna-overview.png", "Schéma ADN de contexte"),
    ("Génomique", "Du gène aux caractéristiques", "Schéma ADN général, pas une mutation observée ni un résultat de modèle.", "dna-overview.png", "Schéma ADN de contexte"),
    ("Apprentissage", "Machine learning", "Les modèles existants sont chargés depuis les artefacts du projet; aucun réentraînement n’a lieu ici.", "colored-neural-network.svg", "Illustration de réseau neuronal"),
    ("Réseaux", "Deep learning et CNN", "Schéma général de CNN. Les checkpoints du projet gardent leurs architectures propres.", "typical-cnn.png", "Schéma de CNN"),
    ("Multimodal", "Fusion IRM et biomarqueurs", "La fusion n’est disponible que lorsque les schémas d’entrée et les prétraitements concordent.", "colored-neural-network.svg", "Illustration de réseau neuronal"),
    ("Pipeline", "Du fichier à l’analyse", "Chargement, préparation et inférence suivent les interfaces documentées par chaque modèle.", "t1-mri.png", "IRM T1 illustrative; pas un pipeline d’inférence"),
    ("Évaluation", "Résultats et explicabilité", "Aucune métrique n’est affichée ici sans export d’évaluation réel.", "typical-cnn.png", "Schéma de CNN, pas un résultat"),
]

MEDIA = {
    "glioblastoma-mri.jpg": ("Christaras A", "CC BY-SA 3.0", "https://commons.wikimedia.org/wiki/File:Glioblastoma_-_MR_sagittal_with_contrast.jpg"),
    "t1-mri.png": ("Mim.cis / Johns Hopkins University", "Domaine public", "https://commons.wikimedia.org/wiki/File:T1-weighted-MRI.png"),
    "t2-mri.jpg": ("Novaksean", "CC BY-SA 4.0", "https://commons.wikimedia.org/wiki/File:Normal_axial_T2-weighted_MR_image_of_the_brain.jpg"),
    "dna-overview.png": ("Michael Ströck", "CC BY-SA 3.0", "https://commons.wikimedia.org/wiki/File:DNA_Overview.png"),
    "colored-neural-network.svg": ("Glosser.ca", "CC BY-SA 3.0", "https://commons.wikimedia.org/wiki/File:Colored_neural_network.svg"),
    "typical-cnn.png": ("Aphex34", "CC BY-SA 4.0", "https://commons.wikimedia.org/wiki/File:Typical_cnn.png"),
}

FEATURES = [
    ("IRM 2D", "Exemples de contraste en deux dimensions", "t1-mri.png"),
    ("IRM 3D", "Volumes et checkpoints présents; pipeline à valider", "irm-3d.svg"),
    ("Biomarqueurs", "Modèles tabulaires TCGA et colonnes attendues", "dna-overview.png"),
    ("Datasets", "Aucune donnée individuelle de patient dans ces visuels", "datasets.svg"),
    ("Deep learning", "Checkpoints conservés comme artefacts entraînés", "typical-cnn.png"),
    ("Entraînement", "Notebooks disponibles pour consulter les méthodes", "metrics.svg"),
    ("Fusion", "À activer seulement après validation des entrées", "colored-neural-network.svg"),
    ("Assistant IA", "Ollama local, sans réponse inventée en cas d’échec", "assistant.svg"),
]

SEARCH_CONTENT = [
    ("Accueil", "Présentation de Brain Council AI et accès aux comptes", "accueil hero connexion inscription", "#accueil"),
    ("À propos", "Objectif du prototype et limites de l’analyse", "recherche prototype limites méthodes", "#apropos"),
    ("Équipe", "Responsabilités en données, apprentissage et évaluation", "équipe medical data engineer deep learning evaluation application", "#equipe"),
    ("Fonctionnalités", "Carrousels et aperçu des modalités disponibles", "fonctionnalites irm 2d irm 3d biomarqueurs tcga fusion assistant", "#fonctionnalites"),
    ("Contact", "Formulaire et coordonnées de contact", "contact message email", "#contact"),
    ("IRM 2D", "Exploration d’images cérébrales en deux dimensions", "image mri irm 2d scanner", "#fonctionnalites"),
    ("IRM 3D", "Exploration de volumes IRM et checkpoints existants", "volume irm 3d checkpoint", "#fonctionnalites"),
    ("Biomarqueurs TCGA", "Modèles tabulaires pour IDH, MGMT et grade", "tcga biomarqueurs idh mgmt grade genes", "#fonctionnalites"),
    ("Fusion multimodale", "Fusion envisageable après validation des entrées", "fusion multimodal irm tcga", "#fonctionnalites"),
    ("Assistant IA", "Assistant de présentation connecté à Ollama", "assistant chatbot ollama questions", "#contact"),
]


def _normalize_search_text(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value.casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def search_sections(query: str, models: list[dict] | None = None) -> list[dict[str, str]]:
    """Search public landing-page sections and model inventory labels."""
    term = _normalize_search_text(query.strip())
    if not term:
        return []
    tokens = term.split()
    results = []
    for title, description, keywords, href in SEARCH_CONTENT:
        searchable = _normalize_search_text(f"{title} {description} {keywords}")
        if term in searchable or all(token in searchable for token in tokens):
            results.append({"title": title, "description": description, "href": href})
    labels = {
        "IRM 2D": "checkpoint IRM 2D",
        "IRM 3D": "checkpoint volume IRM 3D",
        "TCGA": "biomarqueurs tabulaires TCGA IDH MGMT grade",
    }
    for model in models or []:
        name = str(model.get("name", ""))
        searchable = _normalize_search_text(f"{name} {labels.get(name, '')} {' '.join(model.get('files', []))}")
        if term in searchable or all(token in searchable for token in tokens):
            if not any(item["title"] == name for item in results):
                results.append({
                    "title": name,
                    "description": f"Artefacts {'disponibles' if model.get('available') else 'absents'} dans le dépôt.",
                    "href": "#fonctionnalites",
                })
    return results


def _asset_url(filename: str) -> str:
    if filename in MEDIA:
        return f"/app/static/images/carousel/{escape(filename)}"
    return f"/app/static/{escape(filename)}"


def render_project_carousel(component_html):
    slides, indicators = [], []
    for index, (tag, title, copy, filename, alt) in enumerate(PROJECT_SLIDES):
        active = " active" if index == 0 else ""
        author, license_name, source = MEDIA[filename]
        credit = f"{author} · {license_name} · Wikimedia Commons"
        slides.append(
            f"<div class='carousel-item{active}' role='group' aria-label='Diapositive {index + 1} sur 12' aria-hidden='{'false' if index == 0 else 'true'}'><div class='project-slide'>"
            f"<figure><img src='{_asset_url(filename)}' alt='{escape(alt)}' loading='{'eager' if index == 0 else 'lazy'}'>"
            f"<figcaption><a href='{escape(source, quote=True)}' target='_blank' rel='noopener noreferrer'>{escape(credit)}</a></figcaption></figure>"
            f"<article><span class='tag'>{escape(tag)}</span><h3>{escape(title)}</h3><p>{escape(copy)}</p></article>"
            "</div></div>"
        )
        indicators.append(
            f"<button type='button' data-slide-to='{index}' "
            f"class='{'active' if index == 0 else ''}' aria-label='Diapositive {index + 1}'></button>"
        )
    page = """<!doctype html><html lang='fr'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>
<style>
:root{--porcelain:#F5F2EC;--night:#202B40;--glacier:#7189A8;--lavender:#A6AFC6;--mauve:#B39BAF;--bronze:#C5A17E;--mist:#DCE3E9}
*{box-sizing:border-box}body{margin:0;color:var(--porcelain);font-family:system-ui,sans-serif;background:transparent}
.panel{padding:38px 42px 52px;border-radius:24px;background:radial-gradient(ellipse at 5% 2%,#7189a844,transparent 40%),radial-gradient(ellipse at 95% 92%,#b39baf55,transparent 42%),linear-gradient(120deg,#202B40,#303b58 58%,#554b62);box-shadow:0 24px 55px #202B4028}
.kicker{color:#D8CAD8;text-transform:uppercase;letter-spacing:.16em;font-size:.75rem}.panel>h2{font-size:clamp(1.8rem,3.3vw,2.7rem);margin:.45rem 0 1rem}
.project-slide{display:grid;grid-template-columns:1fr 1fr;gap:clamp(24px,5vw,66px);align-items:center;min-height:380px;padding:18px 46px}
.project-slide figure{margin:0;border:1px solid #ffffff38;padding:9px;background:#ffffff12;border-radius:18px;box-shadow:0 18px 42px #0004;overflow:hidden}
.project-slide img{width:100%;height:290px;object-fit:contain;border-radius:12px;background:var(--porcelain)}.project-slide figcaption{font-size:.69rem;color:#E1DCE5;padding:8px 2px 0}.project-slide figcaption a{color:inherit}
.tag{color:#D8C3D6;text-transform:uppercase;letter-spacing:.17em;font-size:.75rem}.project-slide h3{font-size:clamp(1.7rem,3vw,2.7rem);line-height:1.12;margin:12px 0}.project-slide p{color:#E0E4EE;font-size:1.02rem;line-height:1.7}
.carousel{position:relative}.carousel-inner{position:relative;overflow:hidden;min-height:380px}.carousel-item{position:absolute;inset:0;display:block;opacity:0;visibility:hidden;pointer-events:none;transition:opacity .7s ease-in-out}.carousel-item.active{position:relative;opacity:1;visibility:visible;pointer-events:auto}.carousel-indicators{position:absolute;left:0;right:0;bottom:-39px;display:flex;justify-content:center;gap:8px}.carousel-indicators [data-slide-to]{width:10px;height:10px;padding:0;border:0;border-radius:20px;background:var(--lavender);opacity:.6;cursor:pointer}.carousel-indicators .active{width:26px;background:var(--bronze);opacity:1}
.carousel-control-prev,.carousel-control-next{position:absolute;z-index:2;width:38px;height:38px;top:46%;display:grid;place-items:center;background:#ffffff20;border:1px solid #ffffff44;border-radius:50%;opacity:1;color:#fff;cursor:pointer}.carousel-control-prev{left:0}.carousel-control-next{right:0}.carousel-control-prev-icon:before{content:'‹';font-size:32px;line-height:1}.carousel-control-next-icon:before{content:'›';font-size:32px;line-height:1}
@media(max-width:760px){.panel{padding:25px 12px 48px}.project-slide{grid-template-columns:1fr;gap:12px;padding:10px 22px;min-height:0}.project-slide img{height:220px}.project-slide p{font-size:.94rem}}
@media(prefers-reduced-motion:reduce){.carousel-item{transition:none!important}}
</style></head><body><section class='panel' aria-label='Carrousel du projet'><span class='kicker'>Le projet · BRAIN COUNCIL AI</span><h2>Relier les modalités, documenter les limites</h2>
<div id='projectCarousel' class='carousel carousel-fade' data-autoplay='5000' tabindex='0' aria-live='polite'><div class='carousel-inner'>""" + "".join(slides) + """</div><div class='carousel-indicators'>""" + "".join(indicators) + """</div>
<button class='carousel-control-prev' type='button' data-slide='prev' aria-label='Précédent'><span class='carousel-control-prev-icon' aria-hidden='true'></span></button>
<button class='carousel-control-next' type='button' data-slide='next' aria-label='Suivant'><span class='carousel-control-next-icon' aria-hidden='true'></span></button></div></section>
<script>(()=>{const root=document.getElementById('projectCarousel');if(!root)return;const slides=[...root.querySelectorAll('.carousel-item')],dots=[...root.querySelectorAll('[data-slide-to]')];let index=0,paused=false,startX=null;const show=n=>{index=(n+slides.length)%slides.length;slides.forEach((el,i)=>{const active=i===index;el.classList.toggle('active',active);el.setAttribute('aria-hidden',String(!active))});dots.forEach((el,i)=>{const active=i===index;el.classList.toggle('active',active);if(active)el.setAttribute('aria-current','true');else el.removeAttribute('aria-current')})};root.addEventListener('click',e=>{const dot=e.target.closest('[data-slide-to]'),control=e.target.closest('[data-slide]');if(dot)show(Number(dot.dataset.slideTo));else if(control)show(index+(control.dataset.slide==='next'?1:-1))});root.addEventListener('pointerdown',e=>{startX=e.clientX});root.addEventListener('pointerup',e=>{if(startX!==null&&Math.abs(e.clientX-startX)>45)show(index+(e.clientX<startX?1:-1));startX=null});root.addEventListener('mouseenter',()=>paused=true);root.addEventListener('mouseleave',()=>paused=false);root.addEventListener('focusin',()=>paused=true);root.addEventListener('focusout',e=>{if(!root.contains(e.relatedTarget))paused=false});root.addEventListener('keydown',e=>{if(e.key==='ArrowRight'){show(index+1);e.preventDefault()}if(e.key==='ArrowLeft'){show(index-1);e.preventDefault()}});setInterval(()=>{if(!paused)show(index+1)},Number(root.dataset.autoplay)||5000)})()</script></body></html>"""
    component_html(page, height=700, scrolling=False)


def render_feature_ticker(component_html):
    cards = []
    repeated = FEATURES * 2
    for title, description, filename in repeated:
        cards.append(
            f"<article class='feature-card'><img src='{_asset_url(filename)}' alt='' loading='lazy'>"
            f"<h3>{escape(title)}</h3><p>{escape(description)}</p></article>"
        )
    page = """<!doctype html><html lang='fr'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><style>
:root{--porcelain:#F5F2EC;--night:#202B40;--glacier:#7189A8;--lavender:#A6AFC6;--mauve:#B39BAF;--bronze:#C5A17E;--mist:#DCE3E9}
*{box-sizing:border-box}body{margin:0;background:transparent;color:var(--night);font-family:system-ui,sans-serif}.ticker{overflow:hidden;padding:15px 0;mask-image:linear-gradient(90deg,transparent,#000 4%,#000 96%,transparent)}
.track{display:flex;gap:16px;width:max-content;animation:marquee 46s linear infinite}.ticker:hover .track{animation-play-state:paused}.feature-card{flex:0 0 235px;min-height:190px;padding:18px;border:1px solid #A6AFC6;border-top:3px solid var(--mauve);border-radius:17px;background:linear-gradient(145deg,var(--porcelain),var(--mist));transition:transform .22s,box-shadow .22s}
.feature-card:hover{transform:scale(1.035);box-shadow:0 13px 27px #202B4024}.feature-card img{width:45px;height:45px;object-fit:contain;border-radius:9px;background:#fff;padding:3px}.feature-card h3{font-size:1rem;margin:12px 0 6px}.feature-card p{font-size:.83rem;line-height:1.5;margin:0;color:#43536B}
@keyframes marquee{to{transform:translateX(-50%)}}@media(max-width:600px){.feature-card{flex-basis:205px;min-height:180px}.track{animation-duration:54s}}@media(prefers-reduced-motion:reduce){.track{animation:none;flex-wrap:wrap;width:auto}.ticker{mask-image:none}}
</style></head><body><section class='ticker' aria-label='Huit fonctionnalités'><div class='track'>""" + "".join(cards) + """</div></section></body></html>"""
    component_html(page, height=245, scrolling=False)
