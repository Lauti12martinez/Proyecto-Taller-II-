import gc
import re
import sys
import threading
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from nltk.corpus import stopwords
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triclase.src.preprocess import preprocess_text

MODELS_DIR = ROOT / "triclase" / "models"
GLOVE_PATH = ROOT / "data" / "external" / "glove.6B.100d.txt"
ADVERSARIAL_PATH = ROOT / "data" / "external" / "adversarial_test.csv"
FINETUNED_DIR = MODELS_DIR / "hf_finetuned"

MAX_TEXT_CHARS = 2000
SPANISH_CHARS = set("¿¡ñáéíóúü")
_ES_STOP = set(stopwords.words("spanish"))
_EN_STOP = set(stopwords.words("english"))
ES_ONLY_STOPWORDS = _ES_STOP - _EN_STOP
EN_ONLY_STOPWORDS = _EN_STOP - _ES_STOP

CLASS_NAMES = {0: "Negativo", 1: "Neutral", 2: "Positivo"}
HF_ZERO_SHOT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"

LABEL_MAP = {
    "negative": 0,
    "neg": 0,
    "label_0": 0,
    "neutral": 1,
    "neu": 1,
    "label_1": 1,
    "positive": 2,
    "pos": 2,
    "label_2": 2,
}

# Cache en memoria para catalogo, modelos livianos y embeddings GloVe bajo demanda.
_MODELS_CATALOG = None
_CLASSIC_CACHE = {}
_FEATURE_NAMES_CACHE = {}
_GLOVE_CACHE = None

# Mantiene un unico Transformer activo para cuidar RAM y VRAM al cambiar de modelo.
_ACTIVE_HF = {"key": None, "tokenizer": None, "model": None, "device": None}
_HF_LOCK = threading.Lock()
_GLOVE_LOCK = threading.Lock()


def get_available_models(refresh=False):
    # Construye y cachea el catalogo dinamico segun los artefactos presentes en disco.
    global _MODELS_CATALOG
    if _MODELS_CATALOG is not None and not refresh:
        return _MODELS_CATALOG

    specs = {}

    opt_entries = [
        ("SGD Optimizado · TF-IDF bigrama", "sgdopt", True),
        ("LogReg Optimizada · BoW bigrama", "logregopt", True),
        ("ComplementNB · TF-IDF bigrama", "compnbopt", False),
        ("LinearSVC Calibrado · TF-IDF bigrama", "linearsvcopt", True),
    ]
    for label, algo, has_coef in opt_entries:
        path = next(iter(sorted(MODELS_DIR.glob(f"pipeline_{algo}_*.joblib"))), None)
        if path is not None:
            specs[label] = {"kind": "pipeline", "path": path, "has_coef": has_coef}

    base_entries = [
        ("LinearSVC Base · TF-IDF bigrama", "model_linearsvc_tfidf_bigram.joblib", "vectorizer_tfidf_bigram.joblib", True),
        ("LogReg Base · TF-IDF bigrama", "model_logreg_tfidf_bigram.joblib", "vectorizer_tfidf_bigram.joblib", True),
    ]
    for label, model_file, vec_file, has_coef in base_entries:
        model_path = MODELS_DIR / model_file
        vec_path = MODELS_DIR / vec_file
        if model_path.exists() and vec_path.exists():
            specs[label] = {"kind": "split", "model_path": model_path, "vec_path": vec_path, "has_coef": has_coef}

    if GLOVE_PATH.exists():
        dense_entries = [
            ("XGBoost · GloVe 100d", "model_xgb_glove.joblib"),
            ("MLP · GloVe 100d", "model_mlp_glove.joblib"),
            ("Random Forest · GloVe 100d", "model_rf_glove.joblib"),
        ]
        for label, filename in dense_entries:
            path = MODELS_DIR / filename
            if path.exists():
                specs[label] = {"kind": "glove", "path": path, "has_coef": False}

    specs["RoBERTa Zero-Shot (Twitter)"] = {"kind": "hf", "model_id": HF_ZERO_SHOT_MODEL, "has_coef": False}
    if (FINETUNED_DIR / "config.json").exists():
        specs["Transformer Fine-Tuneado (Local)"] = {"kind": "hf", "model_id": str(FINETUNED_DIR), "has_coef": False}

    _MODELS_CATALOG = specs
    return _MODELS_CATALOG


def is_model_loaded(model_name):
    # Indica si el modelo elegido y sus recursos pesados ya estan en memoria.
    specs = get_available_models()
    if model_name not in specs:
        return False
    spec = specs[model_name]
    kind = spec["kind"]
    if kind == "pipeline":
        return str(spec["path"]) in _CLASSIC_CACHE
    if kind == "split":
        return str(spec["vec_path"]) in _CLASSIC_CACHE and str(spec["model_path"]) in _CLASSIC_CACHE
    if kind == "glove":
        return _GLOVE_CACHE is not None and str(spec["path"]) in _CLASSIC_CACHE
    return _ACTIVE_HF["key"] == spec["model_id"] and _ACTIVE_HF["model"] is not None


def _get_linear_components(spec):
    # Extrae vectorizador y clasificador tanto de pipelines como de pares separados.
    if spec["kind"] == "pipeline":
        pipe = _load_classic_object(spec["path"])
        return pipe.named_steps["vectorizer"], pipe.named_steps["clf"]
    return _load_classic_object(spec["vec_path"]), _load_classic_object(spec["model_path"])


def _load_classic_object(path):
    # Carga y cachea estimadores y vectorizadores joblib livianos.
    key = str(path)
    if key not in _CLASSIC_CACHE:
        _CLASSIC_CACHE[key] = joblib.load(path)
    return _CLASSIC_CACHE[key]


def _load_glove_vectors():
    # Carga diferida del diccionario GloVe 100d solo si se elige un modelo denso.
    global _GLOVE_CACHE
    if _GLOVE_CACHE is not None:
        return _GLOVE_CACHE

    with _GLOVE_LOCK:
        if _GLOVE_CACHE is not None:
            return _GLOVE_CACHE

        vectors = {}
        with GLOVE_PATH.open("r", encoding="utf-8") as handle:
            for line in handle:
                parts = line.rstrip().split(" ")
                if len(parts) == 101:
                    vectors[parts[0]] = np.asarray(parts[1:], dtype=np.float32)
        _GLOVE_CACHE = vectors
        return _GLOVE_CACHE


def _release_active_hf():
    # Libera el Transformer previo antes de cargar otro para evitar picos de memoria.
    if _ACTIVE_HF["model"] is None:
        return
    _ACTIVE_HF["model"] = None
    _ACTIVE_HF["tokenizer"] = None
    _ACTIVE_HF["key"] = None
    _ACTIVE_HF["device"] = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_hf_model(model_id):
    # Carga diferida del Transformer manteniendo un solo modelo activo en memoria.
    if _ACTIVE_HF["key"] == model_id and _ACTIVE_HF["model"] is not None:
        return _ACTIVE_HF["tokenizer"], _ACTIVE_HF["model"], _ACTIVE_HF["device"]

    _release_active_hf()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    model.to(device)
    model.eval()

    _ACTIVE_HF["key"] = model_id
    _ACTIVE_HF["tokenizer"] = tokenizer
    _ACTIVE_HF["model"] = model
    _ACTIVE_HF["device"] = device
    return tokenizer, model, device


def _softmax(values):
    # Convierte puntajes reales en probabilidades normalizadas numericamente estables.
    shifted = values - np.max(values)
    exp_vals = np.exp(shifted)
    return exp_vals / exp_vals.sum()


def _get_linear_coef(clf):
    # Extrae la matriz de pesos lineales incluso si el clasificador esta calibrado.
    if hasattr(clf, "coef_"):
        return clf.coef_
    if hasattr(clf, "calibrated_classifiers_") and clf.calibrated_classifiers_:
        coefs = [c.estimator.coef_ for c in clf.calibrated_classifiers_ if hasattr(c.estimator, "coef_")]
        if coefs:
            return np.mean(coefs, axis=0)
    return None


def _compute_probs(clf, features):
    # Calcula probabilidades por clase o normaliza margenes de decision si no hay predict_proba.
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(features)[0]
        warning = None
        if clf.__class__.__name__ == "ComplementNB" and getattr(clf, "norm", False):
            warning = (
                "ComplementNB con norm=True normaliza los pesos a escala ~1e-5: el veredicto (argmax) es válido, "
                "pero predict_proba() queda comprimido en ~33.3% al no estar calibrado."
            )
        return probs, warning
    scores = clf.decision_function(features)[0]
    return _softmax(np.asarray(scores, dtype=float)), "Confianza estimada vía softmax de márgenes (SVM sin calibrar)."


def _get_feature_names(vectorizer):
    # Cachea el vocabulario ordenado para evitar recomputarlo en cada consulta.
    key = id(vectorizer)
    if key not in _FEATURE_NAMES_CACHE:
        _FEATURE_NAMES_CACHE[key] = vectorizer.get_feature_names_out()
    return _FEATURE_NAMES_CACHE[key]


def _analyze_linear_features(vectorizer, clf, features, clean_text, pred_id):
    # Calcula cobertura de vocabulario y pesos de tokens presentes para explicabilidad.
    tokens = clean_text.split()
    vocab = getattr(vectorizer, "vocabulary_", {})
    if not tokens or not vocab:
        return [], 0.0

    matched = sum(1 for token in tokens if token in vocab)
    coverage = matched / len(tokens)

    coef = _get_linear_coef(clf)
    if coef is None or features.nnz == 0:
        return [], coverage

    feature_names = _get_feature_names(vectorizer)
    class_weights = coef[pred_id]
    contributions = [
        (str(feature_names[idx]), round(float(val * class_weights[idx]), 4))
        for idx, val in zip(features.indices, features.data)
    ]

    contributions.sort(key=lambda item: abs(item[1]), reverse=True)
    return contributions[:12], coverage


def _map_hf_id2label(id2label):
    # Mapea los indices de salida del config de Hugging Face al esquema 0, 1 y 2.
    index_map = {}
    for raw_idx, raw_name in id2label.items():
        key = str(raw_name).strip().lower()
        if key not in LABEL_MAP:
            raise ValueError(f"Etiqueta inesperada en id2label de Hugging Face: {raw_name}")
        index_map[int(raw_idx)] = LABEL_MAP[key]
    return index_map


def _predict_hf(raw_text, model_id):
    # Ejecuta inferencia Transformer con AutoModel bajo lock para evitar colisiones en GPU.
    with _HF_LOCK:
        tokenizer, model, device = _load_hf_model(model_id)
        encoded = tokenizer(raw_text, return_tensors="pt", truncation=True, max_length=512)
        encoded = {k: v.to(device) for k, v in encoded.items()}

        with torch.no_grad():
            logits = model(**encoded).logits[0].detach().cpu().numpy()

        raw_probs = _softmax(logits)
        index_map = _map_hf_id2label(model.config.id2label)
        ordered = np.zeros(len(CLASS_NAMES), dtype=float)
        for idx, prob in enumerate(raw_probs):
            ordered[index_map[idx]] += float(prob)
        return ordered


def _embed_glove(clean_text):
    # Promedia los vectores GloVe 100d de las palabras conocidas en la resena limpia.
    vectors = _load_glove_vectors()
    tokens = clean_text.split()
    found = [vectors[token] for token in tokens if token in vectors]
    coverage = (len(found) / len(tokens)) if tokens else 0.0
    if not found:
        return np.zeros((1, 100), dtype=np.float32), coverage
    mean_vec = np.mean(found, axis=0, dtype=np.float32).reshape(1, -1)
    return mean_vec, coverage


def validate_english_input(raw_text):
    # Valida longitud, contenido alfabetico e idioma antes de cargar o correr modelos.
    if not raw_text or not str(raw_text).strip():
        return False, "Ingresá una reseña en inglés antes de analizar."

    text = str(raw_text).strip()
    if len(text) > MAX_TEXT_CHARS:
        return False, f"La reseña supera el máximo permitido de {MAX_TEXT_CHARS} caracteres."

    lowered = text.lower()
    words = re.findall(r"[a-záéíóúüñ]+", lowered)
    if not words:
        return False, "Ingresá texto con palabras en inglés (no solo números o símbolos)."

    if any(ch in SPANISH_CHARS for ch in lowered):
        return False, "Detectamos texto en español. Estos modelos fueron entrenados exclusivamente sobre reseñas en inglés."

    es_hits = sum(1 for word in words if word in ES_ONLY_STOPWORDS)
    en_hits = sum(1 for word in words if word in EN_ONLY_STOPWORDS)
    if es_hits >= 1 and es_hits > en_hits:
        return False, "Detectamos texto en español. Estos modelos fueron entrenados exclusivamente sobre reseñas en inglés."

    return True, ""


def predict_sentiment(text, model_name):
    # Ejecuta el flujo completo de inferencia en tiempo real para el modelo elegido.
    ok, error_msg = validate_english_input(text)
    if not ok:
        raise ValueError(error_msg)

    specs = get_available_models()
    if model_name not in specs:
        raise ValueError(f"Modelo no disponible: {model_name}")

    spec = specs[model_name]
    raw_text = str(text).strip()
    clean_text = preprocess_text(raw_text)
    warnings = []

    t0 = time.perf_counter()
    token_weights = []
    vocab_coverage = None

    if spec["kind"] in ("pipeline", "split"):
        vectorizer, clf = _get_linear_components(spec)
        features = vectorizer.transform([clean_text])
        raw_probs, note = _compute_probs(clf, features)
        pred_id = int(np.argmax(raw_probs))
        token_weights, vocab_coverage = _analyze_linear_features(vectorizer, clf, features, clean_text, pred_id)
        if note:
            warnings.append(note)

    elif spec["kind"] == "glove":
        clf = _load_classic_object(spec["path"])
        features, vocab_coverage = _embed_glove(clean_text)
        raw_probs, note = _compute_probs(clf, features)
        pred_id = int(np.argmax(raw_probs))
        if note:
            warnings.append(note)

    else:
        raw_probs = _predict_hf(raw_text, spec["model_id"])
        pred_id = int(np.argmax(raw_probs))

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if vocab_coverage is not None and vocab_coverage < 0.45:
        warnings.append(
            "Aviso: muy pocas palabras coinciden con el vocabulario en inglés del modelo. "
            "Los modelos fueron entrenados sobre reseñas en inglés."
        )

    probabilities = {CLASS_NAMES[i]: round(float(raw_probs[i]), 4) for i in range(len(CLASS_NAMES))}
    return {
        "model": model_name,
        "label": CLASS_NAMES[pred_id],
        "label_id": pred_id,
        "probabilities": probabilities,
        "confidence": probabilities[CLASS_NAMES[pred_id]],
        "latency_ms": latency_ms,
        "clean_text": clean_text,
        "token_weights": token_weights,
        "vocab_coverage": vocab_coverage,
        "warning": " ".join(warnings),
    }


def get_top_class_terms(model_name, top_n=12):
    # Extrae los terminos y bigramas con mayor peso positivo por clase desde coef_.
    specs = get_available_models()
    if model_name not in specs:
        raise ValueError(f"Modelo no disponible: {model_name}")

    spec = specs[model_name]
    if spec["kind"] not in ("pipeline", "split"):
        return {}
    vectorizer, clf = _get_linear_components(spec)

    coef = _get_linear_coef(clf)
    if coef is None:
        return {}

    feature_names = _get_feature_names(vectorizer)
    top_terms = {}
    for class_id, class_name in CLASS_NAMES.items():
        top_idx = np.argsort(coef[class_id])[::-1][:top_n]
        top_terms[class_name] = [(str(feature_names[idx]), round(float(coef[class_id][idx]), 4)) for idx in top_idx]
    return top_terms


def load_adversarial_examples():
    # Carga las oraciones adversariales oficiales para seleccionar casos en vivo.
    if not ADVERSARIAL_PATH.exists():
        return []
    df = pd.read_csv(ADVERSARIAL_PATH)
    return [(str(row["text"]), CLASS_NAMES[int(row["sentiment"])]) for _, row in df.iterrows()]
