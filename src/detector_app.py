import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
import spacy


# ============================================================
# PATHS
# ============================================================

MODELS_DIR = Path("models")


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Provenance Panel — Text Authorship Analysis",
    page_icon="◈",
    layout="wide",
)


# ============================================================
# DESIGN SYSTEM
# ============================================================
# Visual language: a forensic linguistics instrument panel.
# Three independent detectors are treated as three separate
# readings on a lab bench, each rendered as a calibrated
# signal meter rather than a generic progress bar. Typeface
# pairing: Space Grotesk (structural/display), IBM Plex Sans
# (body), IBM Plex Mono (all numeric/data readouts).

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

    :root{
        --bg:#E7ECEB;
        --panel:#FFFFFF;
        --ink:#16211F;
        --ink-soft:#57655F;
        --border:#D7DDD6;
        --teal:#1F6F74;
        --teal-soft:#E4EEEC;
        --amber:#B8843A;
        --amber-soft:#F6EEDF;
        --brick:#9C3B2E;
        --brick-soft:#F5E6E1;
    }

    html, body, [class*="css"]{
        font-family:'IBM Plex Sans', sans-serif;
    }

    .stApp{
        background:var(--bg);
    }

    /* Streamlit's own theme sets text color on markdown paragraphs
       with high specificity; force our ink color back on every
       piece of copy we render, while letting our accent classes
       (below) win on top of this via higher selector specificity. */
    div[data-testid="stMarkdownContainer"]{
        color:var(--ink) !important;
    }
    div[data-testid="stMarkdownContainer"] .ph-mark span{
        color:var(--teal) !important;
    }
    div[data-testid="stMarkdownContainer"] .ph-verdict.ai .ph-verdict-label,
    div[data-testid="stMarkdownContainer"] .ph-verdict.ai .ph-verdict-figure{
        color:var(--brick) !important;
    }
    div[data-testid="stMarkdownContainer"] .ph-verdict.human .ph-verdict-label,
    div[data-testid="stMarkdownContainer"] .ph-verdict.human .ph-verdict-figure{
        color:var(--teal) !important;
    }
    div[data-testid="stMarkdownContainer"] .ph-meter-call.ai{
        color:var(--brick) !important;
    }
    div[data-testid="stMarkdownContainer"] .ph-meter-call.human{
        color:var(--teal) !important;
    }
    div[data-testid="stMarkdownContainer"] .ph-sub,
    div[data-testid="stMarkdownContainer"] .ph-code,
    div[data-testid="stMarkdownContainer"] .ph-eyebrow,
    div[data-testid="stMarkdownContainer"] .ph-caption,
    div[data-testid="stMarkdownContainer"] .ph-footer,
    div[data-testid="stMarkdownContainer"] .ph-stat-label,
    div[data-testid="stMarkdownContainer"] .ph-verdict-tag,
    div[data-testid="stMarkdownContainer"] .ph-verdict-figure-label,
    div[data-testid="stMarkdownContainer"] .ph-meter-scale{
        color:var(--ink-soft) !important;
    }

    #MainMenu, header, footer{visibility:hidden;}

    .block-container{
        padding-top:2.2rem;
        max-width:1080px;
    }

    /* ---------- Letterhead ---------- */
    .ph-letterhead{
        border-bottom:1px solid var(--border);
        padding-bottom:1.1rem;
        margin-bottom:1.6rem;
        display:flex;
        justify-content:space-between;
        align-items:flex-end;
    }
    .ph-letterhead .ph-mark{
        font-family:'Space Grotesk', sans-serif;
        font-weight:700;
        font-size:1.55rem;
        letter-spacing:-0.01em;
    }
    .ph-letterhead .ph-mark span{ color:var(--teal); }
    .ph-letterhead .ph-sub{
        font-family:'IBM Plex Mono', monospace;
        font-size:0.72rem;
        color:var(--ink-soft);
        letter-spacing:0.08em;
        text-transform:uppercase;
        margin-top:0.15rem;
    }
    .ph-letterhead .ph-code{
        font-family:'IBM Plex Mono', monospace;
        font-size:0.72rem;
        color:var(--ink-soft);
        text-align:right;
        line-height:1.5;
    }

    /* ---------- Panels ---------- */
    .ph-panel{
        background:var(--panel);
        border:1px solid var(--border);
        border-radius:3px;
        padding:1.4rem 1.5rem;
    }
    .ph-panel + .ph-panel{ margin-top:1rem; }

    .ph-eyebrow{
        font-family:'IBM Plex Mono', monospace;
        font-size:0.68rem;
        letter-spacing:0.12em;
        text-transform:uppercase;
        color:var(--ink-soft);
        margin-bottom:0.55rem;
        display:block;
    }

    .ph-note{
        border-left:3px solid var(--amber);
        background:var(--amber-soft);
        padding:0.7rem 0.9rem;
        font-size:0.86rem;
        color:var(--ink);
        border-radius:2px;
        margin-top:0.9rem;
    }

    /* ---------- Verdict ---------- */
    .ph-verdict{
        border-radius:3px;
        padding:1.5rem 1.6rem;
        border:1px solid var(--border);
        display:flex;
        justify-content:space-between;
        align-items:center;
        flex-wrap:wrap;
        gap:1rem;
    }
    .ph-verdict.ai{
        background:var(--brick-soft);
        border-color:#E2C3BC;
    }
    .ph-verdict.human{
        background:var(--teal-soft);
        border-color:#BFDAD7;
    }
    .ph-verdict .ph-verdict-label{
        font-family:'Space Grotesk', sans-serif;
        font-weight:600;
        font-size:1.3rem;
    }
    .ph-verdict.ai .ph-verdict-label{ color:var(--brick); }
    .ph-verdict.human .ph-verdict-label{ color:var(--teal); }
    .ph-verdict .ph-verdict-tag{
        font-family:'IBM Plex Mono', monospace;
        font-size:0.72rem;
        letter-spacing:0.1em;
        text-transform:uppercase;
        color:var(--ink-soft);
    }
    .ph-verdict .ph-verdict-figure{
        font-family:'IBM Plex Mono', monospace;
        font-size:2rem;
        font-weight:500;
        line-height:1;
    }
    .ph-verdict.ai .ph-verdict-figure{ color:var(--brick); }
    .ph-verdict.human .ph-verdict-figure{ color:var(--teal); }
    .ph-verdict .ph-verdict-figure-label{
        font-family:'IBM Plex Mono', monospace;
        font-size:0.65rem;
        color:var(--ink-soft);
        text-transform:uppercase;
        letter-spacing:0.08em;
        text-align:right;
    }

    /* ---------- Stat row ---------- */
    .ph-stat{
        font-family:'IBM Plex Mono', monospace;
    }
    .ph-stat .ph-stat-figure{
        font-size:1.5rem;
        font-weight:500;
        color:var(--ink);
    }
    .ph-stat .ph-stat-label{
        font-size:0.68rem;
        letter-spacing:0.08em;
        text-transform:uppercase;
        color:var(--ink-soft);
        margin-top:0.15rem;
    }

    /* ---------- Signal meter (signature element) ---------- */
    .ph-meter-name{
        font-family:'Space Grotesk', sans-serif;
        font-weight:600;
        font-size:0.95rem;
        margin-bottom:0.15rem;
    }
    .ph-meter-call{
        font-family:'IBM Plex Mono', monospace;
        font-size:0.72rem;
        letter-spacing:0.06em;
        text-transform:uppercase;
        margin-bottom:0.6rem;
        display:inline-block;
        padding:0.1rem 0.5rem;
        border-radius:2px;
    }
    .ph-meter-call.ai{ background:var(--brick-soft); color:var(--brick); }
    .ph-meter-call.human{ background:var(--teal-soft); color:var(--teal); }

    .ph-meter-track{
        position:relative;
        height:10px;
        border-radius:2px;
        background:
            repeating-linear-gradient(
                90deg,
                var(--border) 0, var(--border) 1px,
                transparent 1px, transparent calc(10% - 1px)
            ),
            #E7EBE6;
        margin-bottom:0.35rem;
        overflow:visible;
    }
    .ph-meter-fill{
        position:absolute;
        top:0; left:0; bottom:0;
        border-radius:2px;
    }
    .ph-meter-fill.ai{ background:var(--brick); }
    .ph-meter-fill.human{ background:var(--teal); }
    .ph-meter-pin{
        position:absolute;
        top:-3px;
        width:2px;
        height:16px;
        background:var(--ink);
    }
    .ph-meter-scale{
        display:flex;
        justify-content:space-between;
        font-family:'IBM Plex Mono', monospace;
        font-size:0.62rem;
        color:var(--ink-soft);
    }
    .ph-meter-readout{
        font-family:'IBM Plex Mono', monospace;
        font-size:1.15rem;
        font-weight:500;
        float:right;
    }

    /* ---------- Feature table caption ---------- */
    .ph-caption{
        font-family:'IBM Plex Mono', monospace;
        font-size:0.72rem;
        color:var(--ink-soft);
        letter-spacing:0.04em;
    }

    /* ---------- Divider ---------- */
    .ph-hr{
        border:none;
        border-top:1px solid var(--border);
        margin:1.6rem 0 1.2rem 0;
    }

    /* ---------- Footer ---------- */
    .ph-footer{
        font-family:'IBM Plex Mono', monospace;
        font-size:0.68rem;
        color:var(--ink-soft);
        letter-spacing:0.03em;
        line-height:1.6;
    }

    /* Streamlit widget restyle */
    .stTextArea textarea{
        font-family:'IBM Plex Mono', monospace;
        font-size:0.92rem;
        border-radius:3px !important;
        border:1px solid var(--border) !important;
        background:var(--panel) !important;
        color:var(--ink) !important;
        box-shadow:none !important;
    }
    .stTextArea textarea:focus{
        border-color:var(--teal) !important;
        box-shadow:0 0 0 1px var(--teal) !important;
    }
    .stTextArea textarea::placeholder{
        color:var(--ink-soft) !important;
        opacity:0.7;
    }
    .stButton > button{
        font-family:'Space Grotesk', sans-serif;
        font-weight:600;
        letter-spacing:0.02em;
        background:var(--teal) !important;
        color:#FFFFFF !important;
        border:1px solid var(--teal) !important;
        border-radius:3px;
        padding:0.55rem 1rem;
    }
    .stButton > button p{
        color:#FFFFFF !important;
    }
    .stButton > button:hover{
        background:var(--ink) !important;
        border-color:var(--ink) !important;
        color:#FFFFFF !important;
    }
    .stButton > button:focus:not(:active){
        box-shadow:0 0 0 1px var(--teal) !important;
        color:#FFFFFF !important;
    }
    div[data-testid="stExpander"]{
        border:1px solid var(--border);
        border-radius:3px;
        background:var(--panel);
    }
    div[data-testid="stExpander"] summary{
        color:var(--ink) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# LOAD MODELS
# ============================================================

@st.cache_resource
def load_models():

    vectorizer = joblib.load(
        MODELS_DIR / "tfidf_vectorizer.joblib"
    )

    lr_model = joblib.load(
        MODELS_DIR / "logistic_regression.joblib"
    )

    svm_model = joblib.load(
        MODELS_DIR / "linear_svm.joblib"
    )

    scaler = joblib.load(
        MODELS_DIR / "linguistic_scaler.joblib"
    )

    linguistic_model = joblib.load(
        MODELS_DIR / "linguistic_detector.joblib"
    )

    feature_names = joblib.load(
        MODELS_DIR / "linguistic_features.joblib"
    )

    return (
        vectorizer,
        lr_model,
        svm_model,
        scaler,
        linguistic_model,
        feature_names,
    )


# ============================================================
# LOAD SPACY
# ============================================================

@st.cache_resource
def load_spacy():

    try:
        return spacy.load("en_core_web_sm")
    except Exception:
        return None


# ============================================================
# LINGUISTIC FEATURE EXTRACTION
# ============================================================

def extract_linguistic_features(text, nlp):

    doc = nlp(text)

    words = [
        token
        for token in doc
        if not token.is_space
        and not token.is_punct
    ]

    word_texts = [
        token.text
        for token in words
    ]

    word_count = len(words)

    if word_count == 0:
        return None

    # --------------------------------------------------------
    # Basic lexical features
    # --------------------------------------------------------

    unique_words = len(
        set(
            word.lower()
            for word in word_texts
        )
    )

    type_token_ratio = (
        unique_words / word_count
        if word_count
        else 0
    )

    word_lengths = [
        len(word)
        for word in word_texts
    ]

    avg_word_length = np.mean(
        word_lengths
    )

    word_length_std = np.std(
        word_lengths
    )

    # --------------------------------------------------------
    # Repetition
    # --------------------------------------------------------

    repetition_ratio = (
        1 - type_token_ratio
    )

    # --------------------------------------------------------
    # Stopwords
    # --------------------------------------------------------

    stopword_count = sum(
        token.is_stop
        for token in words
    )

    stopword_ratio = (
        stopword_count / word_count
    )

    # --------------------------------------------------------
    # Punctuation
    # --------------------------------------------------------

    total_chars = max(
        len(text),
        1
    )

    punctuation_count = sum(
        token.is_punct
        for token in doc
    )

    punctuation_density = (
        punctuation_count / total_chars
    )

    comma_density = (
        text.count(",")
        / total_chars
    )

    question_density = (
        text.count("?")
        / total_chars
    )

    exclamation_density = (
        text.count("!")
        / total_chars
    )

    digit_density = sum(
        char.isdigit()
        for char in text
    ) / total_chars

    uppercase_density = sum(
        char.isupper()
        for char in text
    ) / total_chars

    # --------------------------------------------------------
    # POS ratios
    # --------------------------------------------------------

    def pos_ratio(pos):

        return sum(
            token.pos_ == pos
            for token in words
        ) / word_count

    noun_ratio = pos_ratio("NOUN")
    verb_ratio = pos_ratio("VERB")
    adjective_ratio = pos_ratio("ADJ")
    adverb_ratio = pos_ratio("ADV")
    pronoun_ratio = pos_ratio("PRON")
    determiner_ratio = pos_ratio("DET")
    preposition_ratio = pos_ratio("ADP")
    conjunction_ratio = pos_ratio("CCONJ")
    subordinator_ratio = pos_ratio("SCONJ")
    auxiliary_ratio = pos_ratio("AUX")
    proper_noun_ratio = pos_ratio("PROPN")
    number_ratio = pos_ratio("NUM")

    # --------------------------------------------------------
    # Dependency ratios
    # --------------------------------------------------------

    root_count = sum(
        token.dep_ == "ROOT"
        for token in words
    )

    subject_count = sum(
        token.dep_ in {
            "nsubj",
            "nsubjpass",
            "csubj",
            "csubjpass",
        }
        for token in words
    )

    object_count = sum(
        token.dep_ in {
            "dobj",
            "obj",
            "iobj",
        }
        for token in words
    )

    modifier_count = sum(
        token.dep_ in {
            "amod",
            "advmod",
            "nmod",
        }
        for token in words
    )

    prepositional_modifier_count = sum(
        token.dep_ in {
            "prep",
            "pobj",
        }
        for token in words
    )

    root_ratio = (
        root_count / word_count
    )

    subject_ratio = (
        subject_count / word_count
    )

    object_ratio = (
        object_count / word_count
    )

    modifier_ratio = (
        modifier_count / word_count
    )

    prepositional_modifier_ratio = (
        prepositional_modifier_count
        / word_count
    )

    # --------------------------------------------------------
    # Dependency depth
    # --------------------------------------------------------

    depths = []

    for token in words:

        depth = 0
        current = token

        while current.head != current:

            depth += 1
            current = current.head

            if depth > 100:
                break

        depths.append(depth)

    avg_dependency_depth = (
        np.mean(depths)
        if depths
        else 0
    )

    max_dependency_depth = (
        np.max(depths)
        if depths
        else 0
    )

    # --------------------------------------------------------
    # Return feature dictionary
    # --------------------------------------------------------

    return {
        "type_token_ratio": type_token_ratio,
        "avg_word_length": avg_word_length,
        "word_length_std": word_length_std,
        "repetition_ratio": repetition_ratio,
        "stopword_ratio": stopword_ratio,
        "punctuation_density": punctuation_density,
        "comma_density": comma_density,
        "question_density": question_density,
        "exclamation_density": exclamation_density,
        "digit_density": digit_density,
        "uppercase_density": uppercase_density,

        "noun_ratio": noun_ratio,
        "verb_ratio": verb_ratio,
        "adjective_ratio": adjective_ratio,
        "adverb_ratio": adverb_ratio,
        "pronoun_ratio": pronoun_ratio,
        "determiner_ratio": determiner_ratio,
        "preposition_ratio": preposition_ratio,
        "conjunction_ratio": conjunction_ratio,
        "subordinator_ratio": subordinator_ratio,
        "auxiliary_ratio": auxiliary_ratio,
        "proper_noun_ratio": proper_noun_ratio,
        "number_ratio": number_ratio,

        "root_ratio": root_ratio,
        "subject_ratio": subject_ratio,
        "object_ratio": object_ratio,
        "modifier_ratio": modifier_ratio,
        "prepositional_modifier_ratio":
            prepositional_modifier_ratio,

        "avg_dependency_depth":
            avg_dependency_depth,

        "max_dependency_depth":
            max_dependency_depth,
    }


# ============================================================
# UI HELPERS (presentation only — no scoring logic lives here)
# ============================================================

def render_meter(name, probability, prediction, key_hint=""):
    """Renders one detector's reading as a calibrated signal meter."""

    call_class = "ai" if prediction == 1 else "human"
    call_text = "AI-flagged" if prediction == 1 else "Human-flagged"
    pct = probability * 100

    st.markdown(
        f"""
        <div class="ph-meter-name">{name}</div>
        <span class="ph-meter-call {call_class}">{call_text}</span>
        <span class="ph-meter-readout">{pct:.1f}%</span>
        <div style="clear:both;"></div>
        <div class="ph-meter-track">
            <div class="ph-meter-fill {call_class}" style="width:{pct:.2f}%;"></div>
            <div class="ph-meter-pin" style="left:calc({pct:.2f}% - 1px);"></div>
        </div>
        <div class="ph-meter-scale">
            <span>0</span><span>25</span><span>50</span><span>75</span><span>100</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# LETTERHEAD
# ============================================================

st.markdown(
    """
    <div class="ph-letterhead">
        <div>
            <div class="ph-mark">◈ Provenance <span>Panel</span></div>
            <div class="ph-sub">Multi-detector text authorship analysis</div>
        </div>
        <div class="ph-code">
            INSTRUMENT&nbsp;SET&nbsp;·&nbsp;TF-IDF&nbsp;LR&nbsp;/&nbsp;SVM&nbsp;/&nbsp;LINGUISTIC<br>
            STATUS&nbsp;·&nbsp;RESEARCH&nbsp;PROTOTYPE
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="ph-panel">
        <span class="ph-eyebrow">About this instrument</span>
        Paste a passage below and it will be read by three independent
        detector families trained for this research project: a TF-IDF
        logistic regression classifier, a TF-IDF linear SVM, and a
        detector built purely on linguistic and syntactic structure.
        Each reports its own reading; the panel does not collapse them
        into a single ground truth.
        <div class="ph-note">
            This is a research prototype. Readings reflect detector
            behavior under this project's experimental configuration
            and are not proof that a text was or was not written by AI.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("<div style='height:1.1rem'></div>", unsafe_allow_html=True)


# ============================================================
# LOAD
# ============================================================

try:

    (
        vectorizer,
        lr_model,
        svm_model,
        scaler,
        linguistic_model,
        feature_names,
    ) = load_models()

except Exception as e:

    st.error(
        f"Could not load detector models: {e}"
    )

    st.stop()


nlp = load_spacy()

if nlp is None:

    st.error(
        "spaCy model 'en_core_web_sm' is not available."
    )

    st.code(
        "python -m spacy download en_core_web_sm"
    )

    st.stop()


# ============================================================
# TEXT INPUT
# ============================================================

st.markdown(
    "<span class='ph-eyebrow'>Specimen text</span>",
    unsafe_allow_html=True,
)

text = st.text_area(
    "Enter text to analyze",
    height=220,
    placeholder="Paste a paragraph here...",
    label_visibility="collapsed",
)

analyze_clicked = st.button(
    "Run analysis",
    type="primary",
    use_container_width=True,
)


# ============================================================
# ANALYZE
# ============================================================

if analyze_clicked:

    if not text.strip():

        st.warning(
            "Please enter some text first."
        )

        st.stop()


    if len(text.split()) < 20:

        st.markdown(
            """
            <div class="ph-note">
                Very short texts may produce less reliable detector
                results. For research use, longer passages are recommended.
            </div>
            """,
            unsafe_allow_html=True,
        )


    # ========================================================
    # TF-IDF
    # ========================================================

    X_text = vectorizer.transform(
        [text]
    )


    lr_probability = (
        lr_model
        .predict_proba(X_text)[0, 1]
    )

    lr_prediction = (
        lr_model
        .predict(X_text)[0]
    )


    # ========================================================
    # SVM
    # ========================================================

    svm_prediction = (
        svm_model
        .predict(X_text)[0]
    )

    svm_score = (
        svm_model
        .decision_function(X_text)[0]
    )

    # Convert SVM decision score to
    # a probability-like value using
    # a logistic transformation.
    svm_probability = (
        1 / (1 + np.exp(-svm_score))
    )


    # ========================================================
    # LINGUISTIC DETECTOR
    # ========================================================

    features = extract_linguistic_features(
        text,
        nlp,
    )

    feature_df = pd.DataFrame(
        [features]
    )

    feature_df = feature_df[
        feature_names
    ]

    X_ling = scaler.transform(
        feature_df
    )

    linguistic_probability = (
        linguistic_model
        .predict_proba(X_ling)[0, 1]
    )

    linguistic_prediction = (
        linguistic_model
        .predict(X_ling)[0]
    )


    # ========================================================
    # DETECTOR AGREEMENT
    # ========================================================

    predictions = [
        int(lr_prediction),
        int(svm_prediction),
        int(linguistic_prediction),
    ]

    ai_votes = sum(
        prediction == 1
        for prediction in predictions
    )

    human_votes = 3 - ai_votes


    if ai_votes >= 2:

        final_label = (
            "LIKELY AI-GENERATED"
        )

    else:

        final_label = (
            "LIKELY HUMAN-WRITTEN"
        )


    mean_probability = np.mean(
        [
            lr_probability,
            svm_probability,
            linguistic_probability,
        ]
    )


    # ========================================================
    # RESULT
    # ========================================================

    st.markdown("<hr class='ph-hr'>", unsafe_allow_html=True)

    st.markdown(
        "<span class='ph-eyebrow'>Overall assessment</span>",
        unsafe_allow_html=True,
    )

    verdict_class = "ai" if ai_votes >= 2 else "human"
    verdict_icon = "▲" if ai_votes >= 2 else "●"

    st.markdown(
        f"""
        <div class="ph-verdict {verdict_class}">
            <div>
                <div class="ph-verdict-tag">Panel verdict</div>
                <div class="ph-verdict-label">{verdict_icon} {final_label}</div>
            </div>
            <div style="text-align:right;">
                <div class="ph-verdict-figure">{mean_probability * 100:.1f}%</div>
                <div class="ph-verdict-figure-label">Mean AI probability</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            f"""
            <div class="ph-panel ph-stat">
                <div class="ph-stat-figure">{mean_probability * 100:.1f}%</div>
                <div class="ph-stat-label">Overall AI probability</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            f"""
            <div class="ph-panel ph-stat">
                <div class="ph-stat-figure">{ai_votes} / 3</div>
                <div class="ph-stat-label">AI votes</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            f"""
            <div class="ph-panel ph-stat">
                <div class="ph-stat-figure">{max(ai_votes, human_votes)} / 3</div>
                <div class="ph-stat-label">Detector agreement</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


    # ========================================================
    # INDIVIDUAL DETECTORS — signal meters
    # ========================================================

    st.markdown("<hr class='ph-hr'>", unsafe_allow_html=True)

    st.markdown(
        "<span class='ph-eyebrow'>Individual detector readings</span>",
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown('<div class="ph-panel">', unsafe_allow_html=True)
        render_meter(
            "TF-IDF Logistic Regression",
            lr_probability,
            lr_prediction,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="ph-panel">', unsafe_allow_html=True)
        render_meter(
            "TF-IDF Linear SVM",
            svm_probability,
            svm_prediction,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with c3:
        st.markdown('<div class="ph-panel">', unsafe_allow_html=True)
        render_meter(
            "Linguistic Detector",
            linguistic_probability,
            linguistic_prediction,
        )
        st.markdown("</div>", unsafe_allow_html=True)


    # ========================================================
    # INTERPRETATION
    # ========================================================

    st.markdown("<hr class='ph-hr'>", unsafe_allow_html=True)

    st.markdown(
        "<span class='ph-eyebrow'>Interpretation</span>",
        unsafe_allow_html=True,
    )

    if ai_votes == 3:

        interpretation = (
            "All three detector families classify the text as AI. "
            "This represents strong detector agreement under this "
            "research configuration."
        )

    elif ai_votes == 2:

        interpretation = (
            "Two of the three detector families classify the text "
            "as AI. The detectors show majority agreement, but some "
            "disagreement is present."
        )

    elif ai_votes == 1:

        interpretation = (
            "Only one detector classifies the text as AI. This is a "
            "detector-disagreement case and should not be treated as "
            "a definitive classification."
        )

    else:

        interpretation = (
            "All three detector families classify the text as "
            "human-written under this configuration."
        )

    st.markdown(
        f"""
        <div class="ph-panel">{interpretation}</div>
        """,
        unsafe_allow_html=True,
    )


    # ========================================================
    # LINGUISTIC FEATURES
    # ========================================================

    st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)

    with st.expander(
        "View extracted linguistic features"
    ):

        st.markdown(
            "<span class='ph-caption'>Raw feature vector fed to the "
            "linguistic detector, pre-scaling.</span>",
            unsafe_allow_html=True,
        )

        display_features = feature_df.T

        display_features.columns = [
            "Value"
        ]

        st.dataframe(
            display_features,
            use_container_width=True,
        )


# ============================================================
# FOOTER
# ============================================================

st.markdown("<hr class='ph-hr'>", unsafe_allow_html=True)

st.markdown(
    """
    <div class="ph-footer">
        AI TEXT DETECTOR RESEARCH — PHASE 9 INTERACTIVE PROTOTYPE<br>
        This tool is an experimental research application and should
        not be used as definitive evidence of AI authorship.
    </div>
    """,
    unsafe_allow_html=True,
)