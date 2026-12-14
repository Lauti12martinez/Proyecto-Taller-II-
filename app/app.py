import argparse
import html
import json
import sys
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.inference import (
    get_available_models,
    get_top_class_terms,
    is_model_loaded,
    load_adversarial_examples,
    predict_sentiment,
    validate_english_input,
)

FLAGGING_DIR = ROOT / ".gradio" / "flagged"

CLASS_CSS = {
    "Negativo": ("sa-pill-neg", "#ef4444"),
    "Neutral": ("sa-pill-neu", "#f59e0b"),
    "Positivo": ("sa-pill-pos", "#22c55e"),
}

# Descripciones cortas y nivel visual (good, mid, low) mostrados por modelo en el selector.
MODEL_TOOLTIPS = {
    "SGD Optimizado · TF-IDF bigrama": ("good", "Campeón clásico en Test (F1-Macro 0.657, CV 0.657) · Adv 0.565 · Probabilidades nativas + coef_"),
    "LogReg Optimizada · BoW bigrama": ("good", "Mejor optimizado en Adversarial (F1 0.621) · Test 0.653 · Probabilidades nativas + coef_"),
    "ComplementNB · TF-IDF bigrama": ("good", "Bayesiano optimizado · Test F1 0.641 · Adv 0.552 · Liviano y rápido"),
    "LinearSVC Calibrado · TF-IDF bigrama": ("mid", "Mayor Accuracy clásico (0.730) · Test F1 0.617 · Adv 0.551 · Calibrado isotonic"),
    "LinearSVC Base · TF-IDF bigrama": ("good", "Campeón Adversarial clásico (F1 0.647) · Test F1 0.628 · Margen sin calibración nativa"),
    "LogReg Base · TF-IDF bigrama": ("good", "Mejor clásico sin optimizar · Test F1 0.640 · Adv 0.552 · Referencia lineal base"),
    "XGBoost · GloVe 100d": ("low", "Mejor modelo denso en Test (F1 0.554) · Adv 0.277 · Embeddings promedio GloVe"),
    "MLP · GloVe 100d": ("low", "Mejor denso en Adversarial (F1 0.376) · Test F1 0.534 · Red neuronal sobre GloVe"),
    "Random Forest · GloVe 100d": ("low", "Ensamble de árboles sobre GloVe · Test F1 0.495 · Adv 0.335"),
    "RoBERTa Zero-Shot (Twitter)": ("mid", "Transformer preentrenado sin fine-tuning · Test F1 0.617 · Adv 0.579 · Texto crudo"),
    "Transformer Fine-Tuneado (Local)": ("good", "Cota superior Transformer (Test F1 0.738, Acc 0.772) · Adv 0.759 · RoBERTa en Amazon"),
}

CUSTOM_CSS = """
.gradio-container { max-width: 1180px !important; margin: 0 auto !important; padding-top: 14px !important; }
.sa-header { margin-bottom: 10px; padding-bottom: 10px; border-bottom: 1px solid var(--border-color-primary); }
.sa-header h1 { margin: 0; font-size: 1.45rem; font-weight: 700; color: var(--body-text-color); letter-spacing: -0.02em; }
.sa-header p { margin: 4px 0 0 0; font-size: 0.92rem; color: var(--body-text-color-subdued); }
.sa-card { padding: 16px 18px; border: 1px solid var(--border-color-primary); border-radius: var(--block-radius, 10px); background: var(--block-background-fill); color: var(--body-text-color); }
.sa-empty { color: var(--body-text-color-subdued); font-size: 0.92rem; line-height: 1.5; }
.sa-meta { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; font-size: 0.9rem; color: var(--body-text-color-subdued); padding-bottom: 12px; border-bottom: 1px solid var(--border-color-primary); }
.sa-clean { margin: 12px 0 4px 0; font-size: 0.87rem; color: var(--body-text-color-subdued); }
.sa-section-label { margin: 12px 0 6px 0; font-size: 0.87rem; font-weight: 600; color: var(--body-text-color); }
.sa-pill { display: inline-block; padding: 3px 11px; border-radius: 999px; font-weight: 700; font-size: 0.84rem; border: 1px solid transparent; user-select: none; }
.sa-pill-neg { color: #b91c1c; background: #fef2f2; border-color: #fecaca; }
.sa-pill-neu { color: #b45309; background: #fffbeb; border-color: #fde68a; }
.sa-pill-pos { color: #15803d; background: #f0fdf4; border-color: #bbf7d0; }
.dark .sa-pill-neg { color: #fca5a5; background: rgba(239, 68, 68, 0.16); border-color: rgba(248, 113, 113, 0.35); }
.dark .sa-pill-neu { color: #fcd34d; background: rgba(245, 158, 11, 0.16); border-color: rgba(251, 191, 36, 0.35); }
.dark .sa-pill-pos { color: #86efac; background: rgba(34, 197, 94, 0.16); border-color: rgba(74, 222, 128, 0.35); }
.sa-chip { display: inline-block; margin: 3px 4px 3px 0; padding: 3px 9px; border-radius: 999px; font-size: 0.83rem; border: 1px solid transparent; }
.sa-chip-pos { color: #166534; background: #f0fdf4; border-color: #bbf7d0; }
.sa-chip-neg { color: #991b1b; background: #fef2f2; border-color: #fecaca; }
.dark .sa-chip-pos { color: #86efac; background: rgba(34, 197, 94, 0.16); border-color: rgba(74, 222, 128, 0.35); }
.dark .sa-chip-neg { color: #fca5a5; background: rgba(239, 68, 68, 0.16); border-color: rgba(248, 113, 113, 0.35); }
.sa-alert { margin-top: 12px; padding: 9px 12px; border-radius: 8px; font-size: 0.88rem; color: #92400e; background: #fffbeb; border: 1px solid #fcd34d; }
.dark .sa-alert { color: #fde68a; background: rgba(245, 158, 11, 0.14); border-color: rgba(251, 191, 36, 0.35); }
.sa-prob-list { margin-top: 12px; display: flex; flex-direction: column; gap: 8px; }
.sa-prob-row { display: grid; grid-template-columns: 78px 1fr 56px; align-items: center; gap: 10px; font-size: 0.88rem; }
.sa-prob-name { font-weight: 600; color: var(--body-text-color); }
.sa-prob-pct { text-align: right; font-weight: 600; color: var(--body-text-color-subdued); font-variant-numeric: tabular-nums; }
.sa-bar-track { width: 100%; height: 8px; background: var(--background-fill-secondary); border-radius: 999px; overflow: hidden; }
.sa-bar-track-sm { width: 72px; height: 7px; }
.sa-table-wrap { overflow-x: auto; border: 1px solid var(--border-color-primary); border-radius: var(--block-radius, 10px); background: var(--block-background-fill); }
.sa-table { width: 100%; border-collapse: collapse; font-size: 0.91rem; }
.sa-table th { text-align: left; padding: 10px 14px; background: var(--background-fill-secondary); color: var(--body-text-color-subdued); font-weight: 600; border-bottom: 1px solid var(--border-color-primary); white-space: nowrap; }
.sa-table td { padding: 10px 14px; border-bottom: 1px solid var(--border-color-primary); color: var(--body-text-color); vertical-align: middle; }
.sa-table tr:last-child td { border-bottom: none; }
.sa-conf-wrap { display: flex; align-items: center; gap: 8px; }
.sa-notes { margin: 10px 0 0 18px; padding: 0; color: var(--body-text-color-subdued); font-size: 0.85rem; }
.sa-terms-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }
.sa-term-row { margin-bottom: 8px; }
.sa-term-head { display: flex; justify-content: space-between; font-size: 0.86rem; margin-bottom: 3px; color: var(--body-text-color); }
.sa-term-val { color: var(--body-text-color-subdued); font-variant-numeric: tabular-nums; }
.sa-radio-grid, .sa-radio-grid .wrap, .sa-radio-pills, .sa-radio-pills .wrap { overflow: visible !important; }
.sa-radio-grid .wrap { display: grid !important; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 7px; }
.sa-radio-pills .wrap { display: flex !important; flex-wrap: wrap; gap: 7px; }
.sa-radio-grid label, .sa-radio-pills label { position: relative !important; user-select: none !important; -webkit-user-select: none !important; cursor: pointer !important; margin: 0 !important; padding: 8px 11px !important; border-radius: 8px !important; border: 1px solid var(--border-color-primary) !important; background: var(--background-fill-secondary) !important; font-size: 0.84rem !important; font-weight: 500 !important; transition: border-color 0.15s ease, background 0.15s ease, box-shadow 0.15s ease; }
.sa-radio-grid label[data-tier="good"], .sa-radio-pills label[data-tier="good"] { border-color: rgba(34, 197, 94, 0.55) !important; }
.sa-radio-grid label[data-tier="mid"], .sa-radio-pills label[data-tier="mid"] { border-color: rgba(245, 158, 11, 0.55) !important; }
.sa-radio-grid label[data-tier="low"], .sa-radio-pills label[data-tier="low"] { border-color: rgba(239, 68, 68, 0.55) !important; }
.sa-radio-grid label:hover, .sa-radio-pills label:hover { border-color: var(--color-accent, #3b82f6) !important; z-index: 30; }
.sa-radio-grid label[data-tier="good"]:hover, .sa-radio-pills label[data-tier="good"]:hover { border-color: #22c55e !important; }
.sa-radio-grid label[data-tier="mid"]:hover, .sa-radio-pills label[data-tier="mid"]:hover { border-color: #f59e0b !important; }
.sa-radio-grid label[data-tier="low"]:hover, .sa-radio-pills label[data-tier="low"]:hover { border-color: #ef4444 !important; }
.sa-radio-grid label.selected, .sa-radio-pills label.selected { background: rgba(59, 130, 246, 0.16) !important; box-shadow: 0 0 0 1px #3b82f6; font-weight: 600 !important; }
.sa-radio-grid label[data-tooltip]::after, .sa-radio-pills label[data-tooltip]::after { content: attr(data-tooltip); position: absolute; bottom: calc(100% + 7px); left: 50%; transform: translateX(-50%) translateY(4px); width: max-content; max-width: 270px; padding: 7px 10px; border-radius: 8px; background: #0f172a; color: #f8fafc; border: 1px solid #334155; font-size: 0.77rem; font-weight: 400; line-height: 1.35; white-space: normal; box-shadow: 0 8px 20px rgba(0, 0, 0, 0.28); opacity: 0; pointer-events: none; transition: opacity 0.14s ease, transform 0.14s ease; z-index: 999; }
.dark .sa-radio-grid label[data-tooltip]::after, .dark .sa-radio-pills label[data-tooltip]::after { background: #1e293b; color: #f1f5f9; border-color: #475569; }
.sa-radio-grid label[data-tier="good"][data-tooltip]::after, .sa-radio-pills label[data-tier="good"][data-tooltip]::after { border-color: #22c55e; }
.sa-radio-grid label[data-tier="mid"][data-tooltip]::after, .sa-radio-pills label[data-tier="mid"][data-tooltip]::after { border-color: #f59e0b; }
.sa-radio-grid label[data-tier="low"][data-tooltip]::after, .sa-radio-pills label[data-tier="low"][data-tooltip]::after { border-color: #ef4444; }
.sa-radio-grid label:nth-child(odd)[data-tooltip]::after { left: 0; transform: translateY(4px); }
.sa-radio-grid label:nth-child(even)[data-tooltip]::after { left: auto; right: 0; transform: translateY(4px); }
.sa-radio-grid label:nth-child(-n+2)[data-tooltip]::after { top: calc(100% + 7px); bottom: auto; transform: translateY(-4px); }
.sa-radio-pills label[data-tooltip]::after { top: calc(100% + 7px); bottom: auto; transform: translateX(-50%) translateY(-4px); }
.sa-radio-grid label[data-tooltip]:hover::after { opacity: 1; transform: translateX(-50%) translateY(0); }
.sa-radio-grid label:nth-child(odd)[data-tooltip]:hover::after, .sa-radio-grid label:nth-child(even)[data-tooltip]:hover::after { transform: translateY(0); }
.sa-radio-pills label[data-tooltip]:hover::after { opacity: 1; transform: translateX(-50%) translateY(0); }
.sa-examples-grid { display: grid !important; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px !important; margin-top: 8px; }
.sa-example-btn { text-align: left !important; justify-content: flex-start !important; font-size: 0.83rem !important; font-weight: 400 !important; padding: 8px 12px !important; white-space: normal !important; height: auto !important; line-height: 1.35 !important; }
.sa-loading-bar { width: 100%; height: 6px; border-radius: 999px; background: var(--background-fill-secondary); overflow: hidden; margin-top: 12px; position: relative; }
.sa-loading-bar::after { content: ""; position: absolute; top: 0; left: 0; height: 100%; width: 38%; border-radius: 999px; background: linear-gradient(90deg, #2563eb, #60a5fa); animation: sa-shimmer 1.1s infinite ease-in-out; }
.sa-stream-status { margin-top: 10px; font-size: 0.86rem; color: var(--body-text-color-subdued); display: flex; align-items: center; gap: 8px; }
@keyframes sa-shimmer { 0% { transform: translateX(-110%); } 100% { transform: translateX(280%); } }
@media (max-width: 860px) { .sa-terms-grid, .sa-radio-grid .wrap, .sa-examples-grid { grid-template-columns: 1fr; } }
"""

EMPTY_SINGLE_HTML = (
    "<div class='sa-card sa-empty'>"
    "Ingresá una reseña en inglés (o cargá un ejemplo adversarial) y presioná <b>Analizar sentimiento</b> "
    "para ver la distribución de probabilidad, cobertura de vocabulario e influencia por palabra."
    "</div>"
)

EMPTY_COMPARE_HTML = (
    "<div class='sa-card sa-empty'>"
    "Seleccioná los modelos a contrastar y presioná <b>Comparar modelos</b> para ver su veredicto, "
    "confianza y latencia en tiempo real."
    "</div>"
)


def build_theme():
    # Define tema adaptable a modo claro y oscuro con fuente tipografica explicita.
    return gr.themes.Base(
        primary_hue=gr.themes.colors.blue,
        neutral_hue=gr.themes.colors.slate,
        font=[gr.themes.GoogleFont("Plus Jakarta Sans", weights=(400, 500, 600, 700)), "ui-sans-serif", "system-ui", "sans-serif"],
    )


def _render_pill(label):
    # Renderiza etiqueta visual segun la polaridad predicha.
    pill_cls, _ = CLASS_CSS.get(label, ("", "#3b82f6"))
    return f"<span class='sa-pill {pill_cls}'>{html.escape(label)}</span>"


def _render_loading_html(model_name):
    # Muestra tarjeta opaca de carga real solo cuando el modelo requiere inicializacion en memoria.
    return (
        "<div class='sa-card'>"
        f"<div style='font-weight:600;font-size:0.95rem;'>Cargando {html.escape(model_name)} en memoria...</div>"
        "<p class='sa-empty' style='margin:6px 0 0 0;'>"
        "Esta carga inicial ocurre una sola vez por sesión (GloVe / Transformer). Las próximas consultas serán inmediatas."
        "</p>"
        "<div class='sa-loading-bar'></div>"
        "</div>"
    )


def _render_prob_bars(probabilities):
    # Genera barras horizontales ordenadas por probabilidad descendente.
    ordered = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
    rows = []
    for label, prob in ordered:
        _, bar_color = CLASS_CSS.get(label, ("", "#3b82f6"))
        pct = prob * 100.0
        rows.append(
            "<div class='sa-prob-row'>"
            f"<span class='sa-prob-name'>{html.escape(label)}</span>"
            "<div class='sa-bar-track'>"
            f"<div style='width:{pct:.1f}%;height:100%;background:{bar_color};'></div>"
            "</div>"
            f"<span class='sa-prob-pct'>{pct:.1f}%</span>"
            "</div>"
        )
    return "<div class='sa-prob-list'>" + "".join(rows) + "</div>"


def _render_token_chips(token_weights):
    # Construye chips HTML para pesos positivos y negativos de palabras o bigramas.
    if not token_weights:
        return "<p class='sa-empty' style='margin:4px 0 0 0;'>Este modelo no expone pesos lineales por palabra.</p>"

    chips = []
    for token, weight in token_weights:
        chip_cls = "sa-chip-pos" if weight >= 0 else "sa-chip-neg"
        sign = "+" if weight >= 0 else ""
        chips.append(
            f"<span class='sa-chip {chip_cls}'><b>{html.escape(token)}</b> {sign}{weight:.3f}</span>"
        )
    return "<div style='margin-top:4px;'>" + "".join(chips) + "</div>"


def _render_result_card(result):
    # Renderiza la tarjeta unica con veredicto, barras de probabilidad, alertas y chips coef_.
    safe_clean = html.escape(result["clean_text"] or "(vacío tras preprocesar)")

    coverage_item = ""
    if result["vocab_coverage"] is not None:
        coverage_pct = round(result["vocab_coverage"] * 100, 1)
        coverage_item = f"<span><b>Cobertura vocabulario:</b> {coverage_pct}%</span>"

    warning_html = ""
    if result["warning"]:
        warning_html = f"<div class='sa-alert'>{html.escape(result['warning'])}</div>"

    return (
        "<div class='sa-card'>"
        "<div class='sa-meta'>"
        f"{_render_pill(result['label'])}"
        f"<span><b>Confianza:</b> {result['confidence'] * 100:.1f}%</span>"
        f"<span><b>Latencia:</b> {result['latency_ms']} ms</span>"
        f"{coverage_item}"
        "</div>"
        f"{_render_prob_bars(result['probabilities'])}"
        f"{warning_html}"
        f"<p class='sa-clean'><b>Texto preprocesado:</b> <code>{safe_clean}</code></p>"
        f"<p class='sa-section-label'>Aporte por palabra / bigrama hacia {html.escape(result['label'])} (+ a favor, − en contra):</p>"
        f"{_render_token_chips(result['token_weights'])}"
        "</div>"
    )


def run_single_prediction(text, model_name):
    # Valida idioma y entrada antes de cargar o correr cualquier modelo.
    ok, error_msg = validate_english_input(text)
    if not ok:
        gr.Warning(error_msg)
        yield f"<div class='sa-alert' style='margin-top:0;'>{html.escape(error_msg)}</div>", gr.update()
        return

    if not is_model_loaded(model_name):
        yield _render_loading_html(model_name), gr.update()

    try:
        result = predict_sentiment(text, model_name)
    except Exception as err:
        raise gr.Error(f"No se pudo completar la inferencia con {model_name}: {err}")

    yield _render_result_card(result), result["label"]


def on_model_change(text, model_name):
    # Reanaliza automaticamente al seleccionar otro modelo si ya hay texto escrito.
    if not text or not str(text).strip():
        yield EMPTY_SINGLE_HTML, ""
        return
    yield from run_single_prediction(text, model_name)


def _render_comparison_table(rows_html, notes, status_text):
    # Construye la tabla HTML de comparativa y su estado de avance incremental.
    table_html = ""
    if rows_html:
        table_html = (
            "<div class='sa-table-wrap'>"
            "<table class='sa-table'>"
            "<thead><tr>"
            "<th scope='col'>Modelo</th><th scope='col'>Predicción</th><th scope='col'>Confianza</th>"
            "<th scope='col'>Negativo</th><th scope='col'>Neutral</th><th scope='col'>Positivo</th>"
            "<th scope='col'>Latencia</th>"
            "</tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody>"
            "</table>"
            "</div>"
        )

    status_html = ""
    if status_text:
        status_html = (
            "<div class='sa-card' style='margin-top:10px;'>"
            f"<div class='sa-stream-status'><span>{html.escape(status_text)}</span></div>"
            "<div class='sa-loading-bar'></div>"
            "</div>"
        )

    notes_html = f"<ul class='sa-notes'>{''.join(notes)}</ul>" if notes else ""
    return table_html + status_html + notes_html


def run_comparison(text, selected_models):
    # Valida entrada primero y luego evalua los modelos seleccionados en streaming.
    ok, error_msg = validate_english_input(text)
    if not ok:
        gr.Warning(error_msg)
        yield f"<div class='sa-alert' style='margin-top:0;'>{html.escape(error_msg)}</div>"
        return
    if not selected_models:
        gr.Warning("Seleccioná al menos un modelo para comparar.")
        yield gr.update()
        return

    rows_html = []
    notes = []
    total = len(selected_models)

    for idx, model_name in enumerate(selected_models, start=1):
        if not is_model_loaded(model_name):
            yield _render_comparison_table(
                rows_html,
                notes,
                f"Cargando y evaluando {model_name} ({idx}/{total})...",
            )

        try:
            res = predict_sentiment(text, model_name)
        except Exception as err:
            raise gr.Error(f"Fallo al evaluar {model_name}: {err}")

        probs = res["probabilities"]
        conf_pct = res["confidence"] * 100
        _, bar_color = CLASS_CSS.get(res["label"], ("", "#3b82f6"))
        if res["warning"]:
            notes.append(f"<li><b>{html.escape(model_name)}:</b> {html.escape(res['warning'])}</li>")

        rows_html.append(
            "<tr>"
            f"<td style='font-weight:600;'>{html.escape(model_name)}</td>"
            f"<td>{_render_pill(res['label'])}</td>"
            "<td>"
            "<div class='sa-conf-wrap'>"
            "<div class='sa-bar-track sa-bar-track-sm'>"
            f"<div style='width:{conf_pct:.1f}%;height:100%;background:{bar_color};'></div>"
            "</div>"
            f"<span style='font-weight:600;font-variant-numeric:tabular-nums;'>{conf_pct:.1f}%</span>"
            "</div>"
            "</td>"
            f"<td style='font-variant-numeric:tabular-nums;'>{probs['Negativo'] * 100:.1f}%</td>"
            f"<td style='font-variant-numeric:tabular-nums;'>{probs['Neutral'] * 100:.1f}%</td>"
            f"<td style='font-variant-numeric:tabular-nums;'>{probs['Positivo'] * 100:.1f}%</td>"
            f"<td style='color:var(--body-text-color-subdued);font-variant-numeric:tabular-nums;'>{res['latency_ms']} ms</td>"
            "</tr>"
        )
        pending = f"Evaluando siguiente modelo ({idx}/{total} completos)..." if idx < total else ""
        yield _render_comparison_table(rows_html, notes, pending)


def run_top_terms(model_name, top_n):
    # Renderiza tres tarjetas HTML con barras proporcionales para los pesos globales coef_.
    if not model_name:
        return "<div class='sa-card sa-empty'>No hay modelos lineales disponibles.</div>"

    terms = get_top_class_terms(model_name, top_n=int(top_n))
    cards = []
    for class_name in ("Negativo", "Neutral", "Positivo"):
        _, bar_color = CLASS_CSS[class_name]
        items = terms.get(class_name, [])
        max_weight = max((abs(w) for _, w in items), default=1.0) or 1.0

        rows = []
        for term, weight in items:
            pct = min(100.0, (abs(weight) / max_weight) * 100.0)
            sign = "+" if weight >= 0 else ""
            rows.append(
                "<div class='sa-term-row'>"
                "<div class='sa-term-head'>"
                f"<span style='font-weight:500;'>{html.escape(term)}</span>"
                f"<span class='sa-term-val'>{sign}{weight:.2f}</span>"
                "</div>"
                "<div class='sa-bar-track'>"
                f"<div style='width:{pct:.1f}%;height:100%;background:{bar_color};'></div>"
                "</div>"
                "</div>"
            )

        cards.append(
            "<div class='sa-card'>"
            "<div style='display:flex;align-items:center;justify-content:space-between;margin-bottom:12px;'>"
            f"{_render_pill(class_name)}"
            "<span style='font-size:0.78rem;color:var(--body-text-color-subdued);'>Peso (coef_)</span>"
            "</div>"
            + "".join(rows)
            + "</div>"
        )

    return "<div class='sa-terms-grid'>" + "".join(cards) + "</div>"


def build_flag_handler(logger):
    # Crea la funcion de guardado MLOps en .gradio/flagged para casos dudosos.
    def handle_flag(text, model_name, predicted_label, reason):
        ok, error_msg = validate_english_input(text)
        if not ok:
            gr.Warning(error_msg)
            return gr.update()
        label_to_log = predict_sentiment(text, model_name)["label"]
        count = logger.flag([text, model_name, label_to_log, reason or ""])
        gr.Info(f"Caso guardado en .gradio/flagged (total: {count}).")
        return f"Último guardado en `.gradio/flagged` (total acumulado: {count})."

    return handle_flag


def _pick_curated_examples():
    # Selecciona ejemplos adversariales balanceados entre Negativo, Neutral y Positivo.
    all_examples = load_adversarial_examples()
    if not all_examples:
        return [
            "This product is not bad at all, I actually like it.",
            "It is okay, nothing special to write home about.",
            "Looks great in photos, unfortunately it feels super cheap.",
        ]

    picked = []
    counts = {"Positivo": 0, "Neutral": 0, "Negativo": 0}
    for text, sentiment in all_examples:
        if counts.get(sentiment, 0) < 2:
            picked.append(text)
            counts[sentiment] += 1
        if len(picked) == 6:
            break
    return picked


def _render_instant_examples(example_texts, target_box, title):
    # Crea botones de ejemplo que copian texto en 0 ms en el cliente sin requests al servidor.
    gr.Markdown(f"**{title}**")
    with gr.Row(elem_classes=["sa-examples-grid"]):
        for sample in example_texts:
            btn = gr.Button(sample, variant="secondary", size="sm", elem_classes=["sa-example-btn"])
            btn.click(
                fn=None,
                inputs=None,
                outputs=[target_box],
                js=f"() => {json.dumps(sample)}",
                queue=False,
                show_progress="hidden",
                api_visibility="private",
            )


def build_app():
    # Construye la interfaz multipestana en gr.Blocks con ejemplos instantaneos y limites de cola.
    specs = get_available_models()
    model_names = list(specs.keys())
    default_model = model_names[0]
    linear_models = [name for name, spec in specs.items() if spec.get("has_coef")]

    default_compare = list(model_names[:2])
    svc_base = "LinearSVC Base · TF-IDF bigrama"
    if svc_base in specs and svc_base not in default_compare:
        default_compare.append(svc_base)

    examples = _pick_curated_examples()
    logger = gr.CSVLogger()

    with gr.Blocks(title="Strata Analytics — Análisis de Sentimiento") as demo:
        gr.HTML(
            "<div class='sa-header'>"
            "<h1>Análisis de Sentimiento Triclase — Strata Analytics</h1>"
            f"<p>Inferencia en tiempo real sobre {len(model_names)} modelos entrenados "
            "(reseñas de Amazon en inglés · Negativo, Neutral y Positivo).</p>"
            "</div>"
        )

        with gr.Tab("Análisis en vivo"):
            last_label_box = gr.Textbox(label="Predicción", visible=False)
            with gr.Row():
                with gr.Column(scale=1):
                    review_input = gr.Textbox(
                        lines=4,
                        max_length=2000,
                        label="Reseña del producto (en inglés)",
                        placeholder="Ejemplo: This product is not bad at all, I actually like it.",
                    )
                    model_selector = gr.Radio(
                        choices=model_names,
                        value=default_model,
                        label="Modelo activo",
                        elem_classes=["sa-radio-grid"],
                    )
                    analyze_btn = gr.Button("Analizar sentimiento", variant="primary")
                    with gr.Accordion("Reportar caso dudoso (Flag MLOps)", open=False):
                        flag_reason = gr.Textbox(
                            lines=1,
                            max_length=200,
                            label="Motivo del reporte (opcional)",
                            placeholder="Ej: Ironía, negación compleja o neutral dudoso",
                        )
                        flag_btn = gr.Button("Guardar en Flag (.gradio/flagged)", variant="secondary")
                        flag_status = gr.Markdown()

                with gr.Column(scale=1):
                    result_output = gr.HTML(value=EMPTY_SINGLE_HTML)

            logger.setup([review_input, model_selector, last_label_box, flag_reason], str(FLAGGING_DIR))
            _render_instant_examples(examples, review_input, "Casos adversariales de prueba (clic para cargar)")

            analyze_btn.click(
                fn=run_single_prediction,
                inputs=[review_input, model_selector],
                outputs=[result_output, last_label_box],
                concurrency_limit=1,
                concurrency_id="inference",
                show_progress="hidden",
            )
            review_input.submit(
                fn=run_single_prediction,
                inputs=[review_input, model_selector],
                outputs=[result_output, last_label_box],
                concurrency_limit=1,
                concurrency_id="inference",
                show_progress="hidden",
                api_visibility="private",
            )
            model_selector.change(
                fn=on_model_change,
                inputs=[review_input, model_selector],
                outputs=[result_output, last_label_box],
                concurrency_limit=1,
                concurrency_id="inference",
                show_progress="hidden",
                api_visibility="private",
            )
            flag_btn.click(
                fn=build_flag_handler(logger),
                inputs=[review_input, model_selector, last_label_box, flag_reason],
                outputs=[flag_status],
                show_progress="hidden",
                api_visibility="private",
            )

        with gr.Tab("Comparativa cara a cara"):
            gr.Markdown(
                "Compará veredicto y probabilidades entre modelos sobre una misma reseña. "
                "*GloVe y los Transformers cargan bajo demanda la primera vez que los seleccionás.*"
            )
            cmp_input = gr.Textbox(
                lines=3,
                max_length=2000,
                label="Reseña a evaluar (en inglés)",
                placeholder="Ejemplo: Looks great in photos, unfortunately it feels super cheap.",
            )
            cmp_models = gr.CheckboxGroup(
                choices=model_names,
                value=default_compare,
                label="Modelos seleccionados",
            )
            cmp_btn = gr.Button("Comparar modelos", variant="primary")
            cmp_output = gr.HTML(value=EMPTY_COMPARE_HTML)
            _render_instant_examples(examples[:4], cmp_input, "Casos adversariales rápidos")

            cmp_btn.click(
                fn=run_comparison,
                inputs=[cmp_input, cmp_models],
                outputs=[cmp_output],
                concurrency_limit=1,
                concurrency_id="inference",
                show_progress="hidden",
            )
            cmp_input.submit(
                fn=run_comparison,
                inputs=[cmp_input, cmp_models],
                outputs=[cmp_output],
                concurrency_limit=1,
                concurrency_id="inference",
                show_progress="hidden",
                api_visibility="private",
            )

        with gr.Tab("Palabras relevantes (coef_)"):
            gr.Markdown("Términos y bigramas con mayor peso positivo por clase aprendidos sobre el split de entrenamiento.")
            terms_model = gr.Radio(
                choices=linear_models,
                value=linear_models[0] if linear_models else None,
                label="Modelo lineal / optimizado",
                elem_classes=["sa-radio-pills"],
            )
            top_n_slider = gr.Slider(
                minimum=5,
                maximum=20,
                value=12,
                step=1,
                label="Términos por clase",
            )

            initial_terms_html = run_top_terms(linear_models[0], 12) if linear_models else ""
            terms_output = gr.HTML(value=initial_terms_html)

            for trigger in (terms_model.change, top_n_slider.change):
                trigger(
                    fn=run_top_terms,
                    inputs=[terms_model, top_n_slider],
                    outputs=[terms_output],
                    show_progress="hidden",
                    api_visibility="private",
                )

        tooltip_js = f"""() => {{
            const tips = {json.dumps(MODEL_TOOLTIPS, ensure_ascii=False)};
            const applyTips = () => {{
                document.querySelectorAll('.sa-radio-grid label, .sa-radio-pills label').forEach((lbl) => {{
                    const key = lbl.textContent.trim();
                    const entry = tips[key];
                    if (entry) {{
                        const [tier, desc] = entry;
                        if (lbl.getAttribute('data-tier') !== tier) lbl.setAttribute('data-tier', tier);
                        if (lbl.getAttribute('data-tooltip') !== desc) lbl.setAttribute('data-tooltip', desc);
                    }}
                }});
            }};
            applyTips();
            const observer = new MutationObserver(applyTips);
            observer.observe(document.body, {{ childList: true, subtree: true }});
        }}"""
        demo.load(fn=None, inputs=None, outputs=None, js=tooltip_js, queue=False, api_visibility="private")

    return demo


def main():
    parser = argparse.ArgumentParser(description="Lanza la aplicacion web en Gradio para inferencia en tiempo real.")
    parser.add_argument("--share", action="store_true", help="Habilita enlace publico temporal de Gradio.")
    parser.add_argument("--port", type=int, default=7860, help="Puerto HTTP local.")
    args = parser.parse_args()

    demo = build_app()
    demo.queue(default_concurrency_limit=2, max_size=20)
    demo.launch(
        server_port=args.port,
        share=args.share,
        theme=build_theme(),
        css=CUSTOM_CSS,
        footer_links=["gradio", "settings"],
        allowed_paths=[],
        blocked_paths=[".git", ".env", "triclase/models", "triclase/data", "biclase/models", "biclase/data"],
    )


if __name__ == "__main__":
    main()
