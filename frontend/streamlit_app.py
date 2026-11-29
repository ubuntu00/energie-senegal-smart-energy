# ============================================================
# ENERGIE SENEGAL- SMART ENERGY
# Application Streamlit de prediction de consommation electrique
# ============================================================

from pathlib import Path
from datetime import datetime

import joblib
import pandas as pd
import streamlit as st


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Énergie Sénégal | Smart Energy",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "modele_regression_multiple.pkl"

FEATURES = [
    "household_id",
    "heure",
    "jour_semaine",
    "weekend",
    "mois",
    "saison_climatique",
    "temperature_celsius",
    "humidite_relative_pct",
    "vitesse_vent_ms",
]

JOURS = [
    "Lundi", "Mardi", "Mercredi", "Jeudi",
    "Vendredi", "Samedi", "Dimanche"
]
MOIS = [
    "Janvier", "Février", "Mars", "Avril",
    "Mai", "Juin", "Juillet", "Août",
    "Septembre", "Octobre", "Novembre", "Décembre"
]


# ============================================================
# 2. DESIGN - THEME CLAIR, CONTRASTE RENFORCE
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        color-scheme: light !important;
        --page: #F4F7F9;
        --surface: #FFFFFF;
        --navy: #173C4A;
        --navy-2: #244F5D;
        --green: #167568;
        --green-dark: #105C52;
        --green-pale: #E8F4F1;
        --blue: #3978B9;
        --blue-pale: #EAF1FA;
        --amber: #D99148;
        --text: #263746;
        --muted: #637786;
        --border: #DCE5EA;
    }

    html, body, [class*="css"], [data-testid="stAppViewContainer"] {
        font-family: 'DM Sans', sans-serif !important;
    }

    html, body, .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background: var(--page) !important;
        color: var(--text) !important;
    }

    [data-testid="stHeader"] {
        background: rgba(244,247,249,.96) !important;
    }

    [data-testid="stToolbar"] {
        color: var(--navy) !important;
    }

    .block-container {
        max-width: 1380px;
        padding-top: 2.1rem;
        padding-bottom: 3rem;
    }

    /* Textes generaux */
    h1, h2, h3, h4, h5,
    [data-testid="stMarkdownContainer"] h1,
    [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMarkdownContainer"] h3 {
        color: var(--navy) !important;
        font-family: 'DM Sans', sans-serif !important;
        font-weight: 700 !important;
        letter-spacing: -0.025em;
    }

    p, li, label, [data-testid="stCaptionContainer"],
    [data-testid="stMarkdownContainer"] p {
        color: var(--text);
        font-family: 'DM Sans', sans-serif !important;
    }

    [data-testid="stCaptionContainer"] p,
    .muted {
        color: var(--muted) !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #FFFFFF !important;
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] * {
        color: var(--navy);
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: var(--muted) !important;
    }

    /* Labels des widgets: contraste explicite */
    [data-testid="stWidgetLabel"],
    [data-testid="stWidgetLabel"] *,
    [data-testid="stWidgetLabel"] p,
    .stSelectbox label,
    .stNumberInput label,
    .stTextInput label,
    .stRadio label,
    .stSlider label,
    .stDateInput label,
    .stMultiSelect label {
        color: #263746 !important;
        opacity: 1 !important;
        font-weight: 600 !important;
    }

    /* Champs de saisie */
    input, textarea,
    [data-baseweb="input"] input,
    [data-baseweb="textarea"] textarea {
        background: #FFFFFF !important;
        color: #203746 !important;
        -webkit-text-fill-color: #203746 !important;
        caret-color: #167568 !important;
        border-color: #CBD8DF !important;
    }

    input::placeholder, textarea::placeholder {
        color: #7A8994 !important;
        -webkit-text-fill-color: #7A8994 !important;
        opacity: 1 !important;
    }

    /* Selectbox et menus */
    [data-baseweb="select"] > div {
        background: #FFFFFF !important;
        border-color: #CBD8DF !important;
        color: #203746 !important;
    }

    [data-baseweb="select"] *,
    [data-baseweb="popover"] *,
    [role="listbox"] *,
    [role="option"] {
        color: #203746 !important;
        -webkit-text-fill-color: #203746 !important;
    }

    [role="listbox"], [data-baseweb="popover"] {
        background: #FFFFFF !important;
    }

    [role="option"]:hover {
        background: #E8F4F1 !important;
    }

    /* Boutons +/- des champs numeriques */
    [data-testid="stNumberInput"] button {
        background: #F1F5F7 !important;
        color: #173C4A !important;
        border-color: #CBD8DF !important;
    }

    /* Radio et cases */
    [data-testid="stRadio"] label,
    [data-testid="stCheckbox"] label {
        color: #263746 !important;
    }

    /* Boutons */
    .stButton > button,
    .stFormSubmitButton > button,
    [data-testid="stDownloadButton"] > button {
        background: var(--green) !important;
        color: #FFFFFF !important;
        border: 1px solid var(--green) !important;
        border-radius: 10px !important;
        min-height: 44px;
        font-weight: 700 !important;
        transition: all .18s ease;
    }

    .stButton > button:hover,
    .stFormSubmitButton > button:hover,
    [data-testid="stDownloadButton"] > button:hover {
        background: var(--green-dark) !important;
        border-color: var(--green-dark) !important;
        color: #FFFFFF !important;
        transform: translateY(-1px);
    }

    .stButton > button *,
    .stFormSubmitButton > button *,
    [data-testid="stDownloadButton"] > button * {
        color: #FFFFFF !important;
    }

    /* Cartes de mesures */
    [data-testid="stMetric"] {
        background: #FFFFFF !important;
        border: 1px solid var(--border) !important;
        border-radius: 16px !important;
        padding: 18px 20px !important;
        box-shadow: 0 5px 18px rgba(23,60,74,.045);
    }

    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] * {
        color: #637786 !important;
    }

    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] * {
        color: var(--navy) !important;
        font-weight: 800 !important;
    }

    /* Conteneurs et formulaires */
    [data-testid="stForm"],
    [data-testid="stVerticalBlockBorderWrapper"] > div {
        border-color: var(--border) !important;
    }

    [data-testid="stExpander"] {
        background: #FFFFFF !important;
        border: 1px solid var(--border) !important;
        border-radius: 12px !important;
    }

    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary * {
        color: var(--navy) !important;
    }

    /* Tableaux */
    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        background: #FFFFFF !important;
        border: 1px solid var(--border);
        border-radius: 12px;
    }

    /* Onglets */
    [data-baseweb="tab-list"] {
        gap: 8px;
    }

    [data-baseweb="tab"] {
        color: var(--navy) !important;
        font-weight: 600 !important;
    }

    [aria-selected="true"][data-baseweb="tab"] {
        color: var(--green) !important;
    }

    /* Alertes */
    [data-testid="stAlert"] {
        border-radius: 12px !important;
    }

    /* Images */
    [data-testid="stImage"] img {
        border-radius: 16px !important;
        object-fit: cover;
    }

    /* Separateurs et pied de page */
    hr {
        border-color: var(--border) !important;
    }

    footer {
        visibility: hidden;
    }

    /* Classes personnalisees */
    .eyebrow {
        color: var(--green) !important;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: .16em;
        text-transform: uppercase;
        margin-bottom: 8px;
    }

    .hero-card {
        background: linear-gradient(120deg, #FFFFFF 0%, #EDF6F4 100%);
        border: 1px solid #DCEAE6;
        border-radius: 22px;
        padding: 28px 30px;
        margin-bottom: 20px;
    }

    .hero-title {
        color: #173C4A !important;
        font-size: clamp(27px, 3vw, 42px);
        line-height: 1.12;
        font-weight: 800;
        margin: 0 0 12px 0;
    }

    .hero-copy {
        color: #526978 !important;
        font-size: 15px;
        line-height: 1.7;
        max-width: 720px;
    }

    .section-kicker {
        color: #167568 !important;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: .13em;
        text-transform: uppercase;
        margin: 24px 0 7px 0;
    }

    .result-panel {
        background: linear-gradient(135deg, #173C4A 0%, #176B61 100%);
        border-radius: 18px;
        padding: 25px 28px;
        color: #FFFFFF !important;
        margin: 12px 0 18px 0;
    }

    .result-panel * {
        color: #FFFFFF !important;
    }

    .result-label {
        font-size: 12px;
        letter-spacing: .12em;
        font-weight: 700;
        opacity: .85;
    }

    .result-value {
        font-size: clamp(32px, 4vw, 48px);
        font-weight: 800;
        line-height: 1.2;
        margin: 8px 0;
    }

    .result-note {
        font-size: 13px;
        opacity: .85;
    }

    .mini-info {
        background: #FFFFFF;
        border: 1px solid var(--border);
        border-radius: 15px;
        padding: 18px;
        min-height: 130px;
        box-shadow: 0 4px 15px rgba(23,60,74,.035);
    }

    .mini-info h3 {
        font-size: 16px;
        margin: 0 0 8px 0;
    }

    .mini-info p {
        color: #637786 !important;
        font-size: 13px;
        line-height: 1.6;
        margin: 0;
    }

    .footer-note {
        color: #738491 !important;
        text-align: center;
        font-size: 12px;
        padding: 15px 0 5px 0;
    }

    @media (max-width: 700px) {
        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
        }
        .hero-card {
            padding: 20px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. CHARGEMENT ET VERIFICATION DU MODELE
# ============================================================

@st.cache_resource
def charger_modele(chemin_modele):
    return joblib.load(chemin_modele)


if not MODEL_PATH.exists():
    st.error(
        f"Modèle introuvable : {MODEL_PATH}\n\n"
        "Vérifiez que le fichier modele_regression_multiple.pkl "
        "se trouve dans le dossier models/."
    )
    st.stop()

try:
    modele = charger_modele(str(MODEL_PATH))

    if not hasattr(modele, "predict"):
        raise TypeError("Le fichier chargé ne contient pas un modèle avec predict().")

    # Récupération des catégories à partir du pipeline sauvegardé.
    preparation = modele.named_steps["preparation"]
    encodeur = preparation.named_transformers_["categoriel"]
    categories_encodeur = encodeur.categories_

    noms_categories = getattr(encodeur, "feature_names_in_", None)

    if noms_categories is not None:
        categories_par_nom = {
            str(nom): categories_encodeur[i].tolist()
            for i, nom in enumerate(noms_categories)
        }
        menages = sorted(categories_par_nom["household_id"])
        saisons = sorted(categories_par_nom["saison_climatique"])
    else:
        # Compatibilite avec le pipeline actuel :
        # household_id en position 0 et saison_climatique en position 4.
        if len(categories_encodeur) <= 4:
            raise ValueError(
                "Impossible d'identifier les catégories du modèle. "
                "Vérifiez l'ordre des variables catégorielles."
            )
        menages = sorted(categories_encodeur[0].tolist())
        saisons = sorted(categories_encodeur[4].tolist())

    if not menages or not saisons:
        raise ValueError("Les catégories des ménages ou des saisons sont vides.")

except Exception as erreur:
    st.error(f"Erreur lors du chargement du modèle ou de ses catégories : {erreur}")
    st.stop()


# ============================================================
# 4. ETAT DE SESSION
# ============================================================

if "historique" not in st.session_state:
    st.session_state.historique = []

if "historique_simulations" not in st.session_state:
    st.session_state.historique_simulations = []

if "derniere_prediction" not in st.session_state:
    st.session_state.derniere_prediction = None

if "derniere_simulation" not in st.session_state:
    ancienne_simulation = st.session_state.get("simulation_mensuelle_kwh")
    st.session_state.derniere_simulation = (
        {"Consommation_mensuelle_kWh": float(ancienne_simulation)}
        if ancienne_simulation is not None else None
    )

# ============================================================
# 5. FONCTIONS D'AFFICHAGE
# ============================================================

def afficher_hero(titre, description, image_url=None):
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="eyebrow">ÉNERGIE SÉNÉGAL · SMART ENERGY</div>
            <div class="hero-title">{titre}</div>
            <div class="hero-copy">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def afficher_section(titre):
    st.markdown(
        f'<div class="section-kicker">{titre}</div>',
        unsafe_allow_html=True,
    )


def afficher_metric(titre, valeur, aide=None):
    st.metric(label=titre, value=valeur, help=aide)


def formater_nombre(valeur, decimales=2):
    return f"{valeur:,.{decimales}f}".replace(",", "X").replace(".", ",").replace("X", " ")


# ============================================================
# 6. BARRE LATERALE
# ============================================================

with st.sidebar:
    st.markdown(
        """
        <div style="padding:10px 0 4px 0;">
            <div style="font-size:23px;font-weight:800;color:#173C4A;">
                ÉNERGIE SÉNÉGAL
            </div>
            <div style="font-size:10px;letter-spacing:2px;color:#718493;
                        margin-top:5px;">
                SMART ENERGY PLATFORM
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown("### Navigation")

    page = st.radio(
        "Choisir une rubrique",
      [
    "Accueil",
    "Tableau de bord",
    "Prédiction",
    "Simulateur d'appareils",
    "Comparaison énergétique",
    "Analyse du modèle",
    "Historique"
],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("### Paramètres économiques")

    tarif = st.number_input(
        "Tarif du kWh (FCFA)",
        min_value=0.0,
        value=0.0,
        step=5.0,
        help="Saisissez le tarif figurant sur votre contrat ou votre facture.",
    )

    st.caption(
        "Le tarif est fourni par l'utilisateur. "
        "Il n'est pas estimé par le modèle."
    )

    st.divider()
    st.markdown("### À propos")
    st.caption(
        "Projet académique d'analyse et de prévision "
        "de la consommation électrique des ménages à SÉNÉGAL."
    )
    st.caption("Python · Streamlit · Machine Learning")


# ============================================================
# 7. PAGE ACCUEIL
# ============================================================

if page == "Accueil":

    afficher_hero(
        "Mieux comprendre et anticiper l'énergie.",
        "Une plateforme d'analyse et de prédiction de la consommation "
        "électrique des ménages à SÉNÉGAL. Explorez les facteurs associés "
        "aux usages et obtenez une estimation horaire à partir "
        "des paramètres renseignés.",
    )

    afficher_section("Vue d'ensemble")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        afficher_metric("MÉNAGES ÉTUDIÉS", "100", "Ménages présents dans le jeu de données")

    with c2:
        afficher_metric("OBSERVATIONS", "1,67 M", "Observations du dataset final")

    with c3:
        afficher_metric("COEFFICIENT R²", "82,11 %", "Performance rapportée sur le jeu de test")

    with c4:
        afficher_metric("MAE", "0,2609 kWh", "Erreur absolue moyenne sur le jeu de test")

    st.divider()
    afficher_section("Pourquoi cette plateforme ?")

    a, b = st.columns(2)

    with a:
        st.markdown(
            """
            <div class="mini-info">
                <h3>Anticiper la consommation</h3>
                <p>Estimer la consommation horaire d'un ménage selon
                les caractéristiques et conditions renseignées.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with b:
        st.markdown(
            """
            <div class="mini-info">
                <h3>Comprendre les dépenses</h3>
                <p>Convertir une estimation en coût indicatif lorsque
                l'utilisateur renseigne son tarif du kilowattheure.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    c, d = st.columns(2)

    with c:
        st.markdown(
            """
            <div class="mini-info">
                <h3>Explorer les facteurs climatiques</h3>
                <p>Étudier les relations entre température, humidité,
                vitesse du vent et consommation électrique.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with d:
        st.markdown(
            """
            <div class="mini-info">
                <h3>Aider à la décision</h3>
                <p>Disposer d'une estimation indicative pour réfléchir
                à la planification des usages électriques.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    afficher_section("La technologie derrière l'estimation")

    st.markdown(
        """
        Notre application utilise un modèle de **régression linéaire multiple**
        entraîné sur les données historiques de consommation.

        Les variables utilisées sont l'identifiant du ménage, l'heure,
        le jour de la semaine, le statut week-end, le mois, la saison
        climatique, la température, l'humidité relative et la vitesse du vent.

        **Important :** une estimation horaire n'est ni une facture réelle,
        ni une prévision garantie de la consommation future.
        """
    )

# ============================================================
# TABLEAU DE BORD ENERGETIQUE
# ============================================================

elif page == "Tableau de bord":

    afficher_hero(
        "Tableau de bord énergétique",
        "Suivez les estimations de consommation, les simulations "
        "et les indicateurs énergétiques de votre foyer."
    )

    historique = st.session_state.get("historique", [])

    simulation_enregistree = st.session_state.derniere_simulation
    simulation = (
        simulation_enregistree.get("Consommation_mensuelle_kWh")
        if simulation_enregistree else None
    )

    afficher_section("Indicateurs principaux")

    nombre_predictions = len(historique)

    prediction_enregistree = st.session_state.derniere_prediction
    derniere_prediction = (
        prediction_enregistree["Consommation_estimee_kWh"]
        if prediction_enregistree else 0
    )

    cout_derniere_prediction = (
        derniere_prediction * tarif
        if tarif > 0 and prediction_enregistree else 0
    )

    consommation_simulee = (
        simulation if simulation is not None else 0
    )

    c1, c2 = st.columns(2)

    with c1:
        st.metric(
            "NOMBRE DE PRÉDICTIONS",
            nombre_predictions
        )

    with c2:
        st.metric(
            "DERNIÈRE PRÉDICTION",
            f"{formater_nombre(derniere_prediction, 3)} kWh"
        )

    c3, c4 = st.columns(2)

    with c3:
        st.metric(
            "SIMULATION MENSUELLE",
            f"{formater_nombre(consommation_simulee, 2)} kWh"
        )

    with c4:
        st.metric(
            "COÛT INDICATIF DERNIÈRE PRÉDICTION",
            f"{formater_nombre(cout_derniere_prediction, 0)} FCFA"
            if tarif > 0 and prediction_enregistree
            else "Tarif non renseigné"
        )

    st.divider()

    afficher_section("Évolution des prédictions")

    if historique:

        historique_df = pd.DataFrame(historique)

        graphique = historique_df[
            ["Consommation_estimee_kWh"]
        ].copy()

        graphique.index = range(1, len(graphique) + 1)
        graphique.index.name = "Prédiction"

        st.line_chart(graphique)

        moyenne = historique_df[
            "Consommation_estimee_kWh"
        ].mean()

        st.metric(
            "CONSOMMATION MOYENNE ESTIMÉE",
            f"{formater_nombre(moyenne, 3)} kWh"
        )

    else:
        st.info(
            "Effectuez quelques prédictions pour afficher "
            "l'évolution de votre consommation estimée."
        )

    st.divider()

    afficher_section("Conseils pour économiser l'énergie")

    conseils = [
        (
            "Climatisation",
            "Réglez la température autour de 24 à 26 °C "
            "et évitez de laisser fonctionner l'appareil "
            "dans une pièce vide."
        ),
        (
            "Éclairage",
            "Privilégiez les ampoules LED et éteignez "
            "les lumières inutilisées."
        ),
        (
            "Réfrigérateur",
            "Limitez les ouvertures répétées et vérifiez "
            "l'étanchéité des joints."
        ),
        (
            "Télévision et équipements",
            "Éteignez complètement les appareils "
            "qui restent inutilement en veille."
        ),
    ]

    for titre, conseil in conseils:
        with st.expander(titre):
            st.write(conseil)

    st.caption(
        "Les indicateurs sont calculés à partir des prédictions "
        "et simulations effectuées pendant la session actuelle."
    )



# ============================================================
# 8. PAGE PREDICTION
# ============================================================

elif page == "Prédiction":

    afficher_hero(
        "Votre estimation énergétique",
        "Renseignez les caractéristiques du ménage et les conditions "
        "météorologiques pour obtenir une estimation horaire.",
    )

    if st.button("RÉINITIALISER LA DERNIÈRE PRÉDICTION", key="reset_derniere_prediction"):
        st.session_state.derniere_prediction = None
        st.rerun()

    afficher_section("Paramètres de prédiction")

    with st.form("prediction_form", clear_on_submit=False):
        gauche, droite = st.columns(2, gap="large")

        with gauche:
            household_id = st.selectbox(
                "Identifiant du ménage", options=menages, index=0,
                help="Sélectionnez un ménage présent dans les données d'entraînement.",
            )
            heure = st.selectbox(
                "Heure de la journée", options=list(range(24)), index=18,
                format_func=lambda x: f"{x:02d}:00",
            )
            jour_semaine = st.selectbox(
                "Jour de la semaine", options=list(range(7)),
                format_func=lambda x: JOURS[x], index=0,
            )
            mois = st.selectbox(
                "Mois", options=list(range(1, 13)),
                format_func=lambda x: MOIS[x - 1], index=0,
            )

        with droite:
            saison = st.selectbox("Saison climatique", options=saisons)
            temperature = st.number_input(
                "Température (°C)", min_value=0.0, max_value=50.0,
                value=25.0, step=0.5, format="%.1f",
            )
            humidite = st.number_input(
                "Humidité relative (%)", min_value=0.0, max_value=100.0,
                value=70.0, step=1.0, format="%.1f",
            )
            vent = st.number_input(
                "Vitesse du vent (m/s)", min_value=0.0, max_value=20.0,
                value=3.5, step=0.1, format="%.1f",
            )

        lancer = st.form_submit_button(
            "LANCER LA PRÉDICTION", width="stretch", type="primary"
        )

    if lancer:
        weekend = jour_semaine >= 5
        donnees = pd.DataFrame(
            [{
                "household_id": household_id,
                "heure": int(heure),
                "jour_semaine": int(jour_semaine),
                "weekend": bool(weekend),
                "mois": int(mois),
                "saison_climatique": saison,
                "temperature_celsius": float(temperature),
                "humidite_relative_pct": float(humidite),
                "vitesse_vent_ms": float(vent),
            }],
            columns=FEATURES,
        )

        try:
            prediction = float(modele.predict(donnees)[0])
            if not pd.notna(prediction):
                raise ValueError("Le modèle a retourné une valeur non numérique.")

            if prediction < 0:
                st.warning(
                    "Le modèle a retourné une consommation négative. "
                    "Cette valeur n'est pas physiquement interprétable et "
                    "ne sera pas enregistrée."
                )
            else:
                cout = prediction * tarif if tarif > 0 else None
                resultat = {
                    "Date_prediction": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Menage": household_id,
                    "Heure": int(heure),
                    "Jour": JOURS[jour_semaine],
                    "Mois": MOIS[mois - 1],
                    "Saison": saison,
                    "Temperature_C": float(temperature),
                    "Humidite_pct": float(humidite),
                    "Vent_ms": float(vent),
                    "Consommation_estimee_kWh": prediction,
                    "Tarif_FCFA_kWh": float(tarif),
                    "Cout_indicatif_FCFA": cout,
                }
                st.session_state.derniere_prediction = resultat.copy()
                st.session_state.historique.append(resultat.copy())
                st.success("Estimation calculée et enregistrée dans l'historique.")

            with st.expander("Voir les paramètres transmis au modèle"):
                st.dataframe(
                    donnees.T.astype(str).rename(columns={0: "Valeur"}),
                    width="stretch",
                )
        except Exception as erreur:
            st.error(f"La prédiction n'a pas pu être effectuée : {erreur}")
            st.exception(erreur)

    # Réaffichage indépendant du bouton de calcul : le résultat survit à la navigation.
    dernier = st.session_state.derniere_prediction
    if dernier is not None:
        st.divider()
        afficher_section("Dernière prédiction enregistrée")
        st.markdown(
            f"""<div class="result-panel">
                <div class="result-label">CONSOMMATION ÉLECTRIQUE ESTIMÉE</div>
                <div class="result-value">{formater_nombre(dernier['Consommation_estimee_kWh'], 3)} kWh</div>
                <div class="result-note">Ménage : {dernier['Menage']} · {dernier['Date_prediction']}</div>
            </div>""",
            unsafe_allow_html=True,
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("MAE DU MODÈLE", "0,2609 kWh")
        with c2:
            st.metric("R² DU MODÈLE", "82,11 %")
        with c3:
            cout_dernier = dernier.get("Cout_indicatif_FCFA")
            st.metric(
                "COÛT INDICATIF",
                f"{formater_nombre(cout_dernier, 0)} FCFA"
                if cout_dernier is not None else "Tarif non renseigné",
            )


# ============================================================
# 9. SIMULATEUR D'APPAREILS ELECTRIQUES
# ============================================================

elif page == "Simulateur d'appareils":

    afficher_hero(
        "Simulateur de consommation électrique",
        "Estimez la consommation mensuelle de votre foyer "
        "à partir des appareils électriques utilisés.",
    )

    appareils = {
        "Réfrigérateur": 150,
        "Climatiseur": 1200,
        "Téléviseur": 100,
        "Ventilateur": 75,
        "Ordinateur": 200,
        "Éclairage LED": 12,
        "Fer à repasser": 1000,
        "Machine à laver": 500,
        "Micro-ondes": 1000,
        "Pompe à eau": 750,
    }

    if st.button("RÉINITIALISER LA SIMULATION ACTUELLE", key="reset_simulation"):
        st.session_state.derniere_simulation = None
        for nom in appareils:
            for prefixe in ("nombre", "puissance", "heures"):
                st.session_state.pop(f"{prefixe}_{nom}", None)
        st.rerun()

    afficher_section("Configuration des appareils")
    selections = []

    for nom, puissance_defaut in appareils.items():
        with st.expander(nom):
            c1, c2, c3 = st.columns(3)
            with c1:
                nombre = st.number_input(
                    "Nombre", min_value=0, max_value=20, value=0,
                    step=1, key=f"nombre_{nom}",
                )
            with c2:
                puissance = st.number_input(
                    "Puissance (W)", min_value=1, max_value=10000,
                    value=puissance_defaut, step=10, key=f"puissance_{nom}",
                )
            with c3:
                heures = st.number_input(
                    "Heures par jour", min_value=0.0, max_value=24.0,
                    value=0.0, step=0.5, key=f"heures_{nom}",
                )

            if nombre > 0 and heures > 0:
                selections.append({
                    "Appareil": nom,
                    "Nombre": int(nombre),
                    "Puissance_W": float(puissance),
                    "Heures_jour": float(heures),
                    "Consommation_kWh_mois": float(
                        puissance * nombre * heures * 30 / 1000
                    ),
                })

    st.divider()
    afficher_section("Résultats de la simulation")

    # On met à jour le résultat courant uniquement lorsqu'une simulation
    # valide existe. Une configuration vide ne détruit pas l'ancien résultat.
    if selections:
        simulation_df = pd.DataFrame(selections)
        consommation_totale = float(simulation_df["Consommation_kWh_mois"].sum())
        simulation_resultat = {
            "Date_simulation": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Consommation_mensuelle_kWh": consommation_totale,
            "Nombre_types_appareils": len(simulation_df),
            "Details": simulation_df.to_dict(orient="records"),
        }
        st.session_state.derniere_simulation = simulation_resultat

    derniere_simulation = st.session_state.derniere_simulation
    if derniere_simulation is None:
        st.info(
            "Sélectionnez au moins un appareil, indiquez son nombre et "
            "sa durée d'utilisation quotidienne pour obtenir une simulation."
        )
    else:
        consommation_totale = float(
            derniere_simulation["Consommation_mensuelle_kWh"]
        )
        simulation_df = pd.DataFrame(derniere_simulation.get("Details", []))
        cout_total = consommation_totale * tarif if tarif > 0 else None

        c1, c2 = st.columns(2)
        with c1:
            st.metric(
                "CONSOMMATION MENSUELLE",
                f"{formater_nombre(consommation_totale, 2)} kWh",
            )
        with c2:
            st.metric(
                "COÛT MENSUEL INDICATIF",
                f"{formater_nombre(cout_total, 0)} FCFA"
                if cout_total is not None else "Tarif non renseigné",
            )

        if not simulation_df.empty:
            st.markdown("#### Détail par appareil")
            st.dataframe(simulation_df, width="stretch", hide_index=True)
            st.markdown("#### Répartition de la consommation")
            st.bar_chart(
                simulation_df.set_index("Appareil")[["Consommation_kWh_mois"]]
            )

        st.caption(f"Dernière simulation : {derniere_simulation['Date_simulation']}")
        if st.button("ENREGISTRER CETTE SIMULATION DANS L'HISTORIQUE", key="enregistrer_simulation"):
            st.session_state.historique_simulations.append(derniere_simulation.copy())
            st.success("Simulation ajoutée à l'historique.")


# ============================================================
# 10. PAGE COMPARAISON ENERGETIQUE
# ============================================================

elif page == "Comparaison énergétique":

    afficher_hero(
        "Comparaison énergétique",
        "Comparez les résultats de la prédiction Machine Learning "
        "avec ceux de la simulation des appareils électriques.",
    )
    afficher_section("Comparaison des estimations")

    simulation = st.session_state.derniere_simulation
    prediction = st.session_state.derniere_prediction

    if simulation is None:
        st.warning(
            "Aucune simulation disponible. Rendez-vous dans "
            "Simulateur d'appareils et configurez vos équipements."
        )
    elif prediction is None:
        st.warning(
            "Aucune prédiction disponible. Effectuez d'abord "
            "une estimation dans la page Prédiction."
        )
    else:
        simulation_mensuelle = float(simulation["Consommation_mensuelle_kWh"])
        consommation_ml = float(prediction["Consommation_estimee_kWh"])
        consommation_simulee_horaire = simulation_mensuelle / (30 * 24)
        ecart = consommation_ml - consommation_simulee_horaire
        ecart_absolu = abs(ecart)
        ecart_pourcentage = (
            ecart_absolu / consommation_simulee_horaire * 100
            if consommation_simulee_horaire > 0 else 0
        )

        col1, col2 = st.columns(2)
        with col1:
            st.metric("PRÉDICTION MACHINE LEARNING", f"{formater_nombre(consommation_ml, 3)} kWh/h")
        with col2:
            st.metric("SIMULATION MOYENNE", f"{formater_nombre(consommation_simulee_horaire, 3)} kWh/h")

        st.divider()
        afficher_section("Écart entre les deux méthodes")
        col3, col4 = st.columns(2)
        with col3:
            st.metric("ÉCART ABSOLU", f"{formater_nombre(ecart_absolu, 3)} kWh/h")
        with col4:
            st.metric("ÉCART RELATIF", f"{formater_nombre(ecart_pourcentage, 1)} %")

        comparaison_df = pd.DataFrame({
            "Méthode": ["Modèle Machine Learning", "Simulation des appareils"],
            "Consommation horaire moyenne (kWh)": [consommation_ml, consommation_simulee_horaire],
        })
        st.markdown("#### Comparaison graphique")
        st.bar_chart(comparaison_df.set_index("Méthode"))

        st.markdown("#### Interprétation des résultats")
        if ecart > 0:
            st.info(
                "La prédiction du modèle Machine Learning est supérieure "
                "à la consommation horaire moyenne calculée à partir des appareils déclarés."
            )
        elif ecart < 0:
            st.info(
                "La consommation horaire moyenne calculée à partir des appareils "
                "est supérieure à la prédiction du modèle."
            )
        else:
            st.success("Les deux estimations sont identiques.")

        st.markdown("#### Informations utilisées")
        st.write(f"**Ménage :** {prediction['Menage']}")
        st.write(f"**Date de prédiction :** {prediction['Date_prediction']}")
        st.write(f"**Date de simulation :** {simulation.get('Date_simulation', 'Non renseignée')}")
        st.write(f"**Consommation mensuelle simulée :** {formater_nombre(simulation_mensuelle, 2)} kWh")
        st.caption(
            "Attention : la prédiction ML concerne une heure précise, tandis que la simulation "
            "représente une moyenne horaire sur 30 jours. Cette comparaison est indicative "
            "et ne constitue pas une mesure de l'erreur du modèle."
        )


# ============================================================
# 9. PAGE ANALYSE DU MODELE
# ============================================================

elif page == "Analyse du modèle":

    afficher_hero(
        "Comprendre la performance du modèle",
        "Consultez les indicateurs d'évaluation et les limites "
        "de la régression linéaire multiple.",
    )

    afficher_section("Indicateurs mesurés sur le jeu de test")

    c1, c2, c3 = st.columns(3)

    with c1:
        afficher_metric("MAE", "0,2609 kWh", "Erreur absolue moyenne")

    with c2:
        afficher_metric("RMSE", "0,3391 kWh", "Racine de l'erreur quadratique moyenne")

    with c3:
        afficher_metric("R²", "82,11 %", "Coefficient de détermination")

    st.divider()
    afficher_section("Comparaison des modèles")

    comparaison = pd.DataFrame(
        {
            "Modèle": ["Régression linéaire simple", "Régression linéaire multiple"],
            "MAE (kWh)": [0.6345, 0.2609],
            "RMSE (kWh)": [0.7874, 0.3391],
            "R²": [0.0350, 0.8211],
        }
    )

    st.dataframe(
        comparaison,
        width="stretch",
        hide_index=True,
    )

    st.markdown("#### Comparaison du coefficient R²")
    st.bar_chart(
        comparaison.set_index("Modèle")[["R²"]],
        color="#167568",
    )

    st.markdown("#### Comparaison des erreurs")
    st.bar_chart(
        comparaison.set_index("Modèle")[["MAE (kWh)", "RMSE (kWh)"]],
    )

    st.info(
        "Interprétation : sur le jeu de test utilisé, la régression multiple "
        "explique environ 82,11 % de la variance de la variable cible. "
        "Son MAE est de 0,2609 kWh."
    )

   
    st.warning(
        "Généralisation à de nouveaux ménages : une validation distincte "
        "a été réalisée sur 20 ménages absents de l'entraînement. "
        "Les résultats obtenus sont : MAE = 0,4823 kWh, "
        "RMSE = 0,6148 kWh et R² = 0,3817. "
        "La performance est donc plus faible sur des ménages inconnus. "
        "Le modèle principal est actuellement destiné aux ménages "
        "déjà représentés dans ses données d'entraînement."
    )



# ============================================================
# 10. PAGE HISTORIQUE
# ============================================================

elif page == "Historique":

    afficher_hero(
        "Votre historique énergétique",
        "Retrouvez les prédictions et les simulations enregistrées pendant cette session.",
    )

    afficher_section("Historique des prédictions")
    historique_predictions = st.session_state.historique

    if historique_predictions:
        predictions_df = pd.DataFrame(historique_predictions)
        c1, c2 = st.columns(2)
        with c1:
            st.metric("NOMBRE DE PRÉDICTIONS", len(predictions_df))
        with c2:
            moyenne = predictions_df["Consommation_estimee_kWh"].mean()
            st.metric("CONSOMMATION MOYENNE", f"{formater_nombre(moyenne, 3)} kWh")
        st.dataframe(predictions_df, width="stretch", hide_index=True)
        st.line_chart(predictions_df[["Consommation_estimee_kWh"]])
        csv_predictions = predictions_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "TÉLÉCHARGER L'HISTORIQUE DES PRÉDICTIONS",
            data=csv_predictions, file_name="historique_predictions.csv",
            mime="text/csv", width="stretch",
        )
    else:
        st.info("Aucune prédiction enregistrée pour le moment.")

    st.divider()
    afficher_section("Historique des simulations d'appareils")
    historique_simulations = st.session_state.historique_simulations

    if historique_simulations:
        simulations_df = pd.DataFrame([
            {
                "Date_simulation": item.get("Date_simulation"),
                "Consommation_mensuelle_kWh": item.get("Consommation_mensuelle_kWh"),
                "Nombre_types_appareils": item.get("Nombre_types_appareils"),
            }
            for item in historique_simulations
        ])
        st.metric("NOMBRE DE SIMULATIONS", len(simulations_df))
        st.dataframe(simulations_df, width="stretch", hide_index=True)
        st.line_chart(simulations_df.set_index("Date_simulation")[["Consommation_mensuelle_kWh"]])
        csv_simulations = simulations_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "TÉLÉCHARGER L'HISTORIQUE DES SIMULATIONS",
            data=csv_simulations, file_name="historique_simulations.csv",
            mime="text/csv", width="stretch",
        )
    else:
        st.info("Aucune simulation enregistrée pour le moment. Enregistrez-en une depuis le simulateur.")

    st.divider()
    if st.button("EFFACER TOUT L'HISTORIQUE ET LES DERNIERS RÉSULTATS", key="effacer_tout_historique"):
        st.session_state.historique = []
        st.session_state.historique_simulations = []
        st.session_state.derniere_prediction = None
        st.session_state.derniere_simulation = None
        st.rerun()


# ============================================================
# 11. PIED DE PAGE
# ============================================================

st.divider()

f1, f2, f3 = st.columns(3)

with f1:
    st.markdown("**ÉNERGIE SÉNÉGAL**")
    st.caption("Plateforme de prévision énergétique")

with f2:
    st.markdown("**TECHNOLOGIES**")
    st.caption("Python · Streamlit · Machine Learning")

with f3:
    st.markdown("**PROJET ACADÉMIQUE**")
    st.caption("Analyse de la consommation électrique à SÉNÉGAL")

st.markdown(
    '<div class="footer-note">© 2026 ÉNERGIE SÉNÉGAL · '
    'Les estimations sont indicatives et dépendent des paramètres saisis.</div>',
    unsafe_allow_html=True,
)
