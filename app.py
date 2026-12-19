import csv
from datetime import datetime
import html
import json
import os
import re

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import streamlit as st

try:
    import evidence_rag

    RAG_AVAILABLE = True
    RAG_IMPORT_ERROR = None
except Exception as exc:
    evidence_rag = None
    RAG_AVAILABLE = False
    RAG_IMPORT_ERROR = str(exc)

st.set_page_config(page_title="TruthLens AI", page_icon="🔍", layout="wide")

TRANSFORMER_DIR = "models/transformer_model"
STAGE1_MODEL_PATH = "models/model.joblib"
STAGE1_METRICS_PATH = "models/metrics.json"
STAGE1_CM_PATH = "models/confusion_matrix.png"
STAGE2_METRICS_PATH = os.path.join(TRANSFORMER_DIR, "transformer_metrics.json")
STAGE2_CM_PATH = os.path.join(TRANSFORMER_DIR, "transformer_confusion_matrix.png")
FEEDBACK_LOG_PATH = "data/feedback_log.csv"

MAX_EXPLAIN_WORDS_TEXT = 120
MAX_EXPLAIN_CANDIDATES_BERT = 25
MAX_EXPLAIN_CANDIDATES_MLP = 35

FEEDBACK_COLUMNS = [
    "timestamp",
    "text_preview",
    "mlp_verdict",
    "mlp_fake_prob",
    "bert_verdict",
    "bert_fake_prob",
    "hybrid_verdict",
    "rag_query",
    "reviewer_label",
    "reviewer_note",
]


def clean_text(text: str) -> str:
    text = re.sub(r"^.{0,80}\(Reuters\)\s*-\s*", "", str(text), flags=re.IGNORECASE)
    text = re.sub(r"\bReuters\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_short_fallback_query(text: str, max_words: int = 5) -> str:
    cleaned = re.sub(
        r"^(breaking|shocking|unbelievable|urgent|alert|watch|viral)\s*[:!\-]+\s*",
        "",
        str(text or "").strip(),
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"http\S+|www\S+", "", cleaned)
    cleaned = re.sub(r"[^\w\s\-]", " ", cleaned)
    filler = {
        "start", "will", "forward", "groups", "midnight", "today", "tomorrow",
        "hours", "days", "every", "type", "new", "says", "said",
    }
    words = []
    seen = set()
    for w in cleaned.split():
        wl = w.lower()
        if wl in ENGLISH_STOP_WORDS or wl in filler:
            continue
        if len(wl) < 2 and not wl.isdigit():
            continue
        if wl not in seen:
            seen.add(wl)
            words.append(w)
        if len(words) >= max_words:
            break
    return " ".join(words)


def load_json(path: str):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def append_feedback_row(row: dict):
    os.makedirs(os.path.dirname(FEEDBACK_LOG_PATH), exist_ok=True)
    file_exists = os.path.exists(FEEDBACK_LOG_PATH)
    with open(FEEDBACK_LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FEEDBACK_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in FEEDBACK_COLUMNS})


def load_feedback_df():
    if not os.path.exists(FEEDBACK_LOG_PATH):
        return pd.DataFrame(columns=FEEDBACK_COLUMNS)
    try:
        return pd.read_csv(FEEDBACK_LOG_PATH)
    except Exception:
        return pd.DataFrame(columns=FEEDBACK_COLUMNS)


@st.cache_resource
def load_mlp_model():
    if not os.path.exists(STAGE1_MODEL_PATH):
        return None
    return joblib.load(STAGE1_MODEL_PATH)


@st.cache_resource
def load_transformer():
    if not os.path.exists(TRANSFORMER_DIR):
        pass
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        import os as _os
        _weights = _os.path.join(TRANSFORMER_DIR, "model.safetensors")
        _source = str(TRANSFORMER_DIR) if _os.path.exists(_weights) else "bhumiharaman/truthlens-distilbert"
        tokenizer = AutoTokenizer.from_pretrained(_source)
        model = AutoModelForSequenceClassification.from_pretrained(_source)
        model.eval()
        return torch, tokenizer, model, None
    except Exception as e:
        return None, None, None, str(e)


def predict_mlp(model, text: str):
    probs = model.predict_proba([text])[0]
    return float(probs[0]), float(probs[1])


def predict_bert(torch, tokenizer, model, text: str):
    enc = tokenizer(text, truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        logits = model(**enc).logits
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
    return float(probs[0]), float(probs[1])


def pick_candidate_words(text: str, max_candidates: int):
    words = text.split()
    seen = set()
    candidates = []
    for raw in words:
        w = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", raw).lower()
        if len(w) < 3 or w in ENGLISH_STOP_WORDS or w in seen:
            continue
        if not re.search(r"[a-z]", w):
            continue
        seen.add(w)
        candidates.append(w)
        if len(candidates) >= max_candidates:
            break
    return candidates


def mask_word(text: str, word: str) -> str:
    masked = re.sub(rf"\b{re.escape(word)}\b", "", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", masked).strip()


def explain_mlp(model, text: str):
    explain_text = " ".join(text.split()[:MAX_EXPLAIN_WORDS_TEXT])
    candidates = pick_candidate_words(explain_text, MAX_EXPLAIN_CANDIDATES_MLP)
    if not candidates:
        return explain_text, {}

    base_fake, _ = predict_mlp(model, explain_text)
    masked_texts = [mask_word(explain_text, w) for w in candidates]
    probs = model.predict_proba(masked_texts)[:, 0]
    impacts = {w: float(base_fake - p) for w, p in zip(candidates, probs)}
    return explain_text, impacts


def explain_bert(torch, tokenizer, model, text: str):
    explain_text = " ".join(text.split()[:MAX_EXPLAIN_WORDS_TEXT])
    candidates = pick_candidate_words(explain_text, MAX_EXPLAIN_CANDIDATES_BERT)
    if not candidates:
        return explain_text, {}

    base_fake, _ = predict_bert(torch, tokenizer, model, explain_text)
    masked_texts = [mask_word(explain_text, w) for w in candidates]

    impacts = {}
    batch_size = 8
    with torch.no_grad():
        for i in range(0, len(masked_texts), batch_size):
            batch = masked_texts[i : i + batch_size]
            enc = tokenizer(
                batch, truncation=True, padding=True, max_length=256, return_tensors="pt"
            )
            logits = model(**enc).logits
            fake_probs = torch.softmax(logits, dim=-1)[:, 0].cpu().numpy()
            for w, fp in zip(candidates[i : i + batch_size], fake_probs):
                impacts[w] = float(base_fake - fp)
    return explain_text, impacts


def render_highlighted_html(text: str, impacts: dict) -> str:
    if not impacts:
        return f"<p>{html.escape(text)}</p>"

    max_abs = max((abs(v) for v in impacts.values()), default=0.0)
    if max_abs < 1e-6:
        return f"<p>{html.escape(text)}</p>"

    spans = []
    for tok in text.split():
        key = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", tok).lower()
        safe_tok = html.escape(tok)
        if key in impacts and abs(impacts[key]) > 0.002:
            val = impacts[key]
            strength = min(0.85, max(0.18, abs(val) / max_abs * 0.85))
            if val > 0:
                bg = f"rgba(239, 68, 68, {strength:.2f})"
                label = f"Fake impact: {val*100:+.2f}%"
            else:
                bg = f"rgba(34, 197, 94, {strength:.2f})"
                label = f"Real impact: {abs(val)*100:+.2f}%"
            spans.append(
                f'<span title="{label}" style="background-color:{bg};color:#111;'
                f'padding:2px 4px;border-radius:4px;margin:0 1px;display:inline-block;">'
                f"{safe_tok}</span>"
            )
        else:
            spans.append(safe_tok)
    return "<div style='line-height:2.0;font-size:15px;'>" + " ".join(spans) + "</div>"


def plot_word_impacts(impacts: dict, title: str):
    items = sorted(impacts.items(), key=lambda x: abs(x[1]), reverse=True)[:10]
    items = [item for item in items if abs(item[1]) > 0.0005]
    if not items:
        return None

    items.reverse()
    words = [w for w, _ in items]
    vals = [v * 100 for _, v in items]
    colors = ["#ef4444" if v > 0 else "#22c55e" for v in vals]

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.barh(words, vals, color=colors)
    ax.axvline(0, color="#666", linewidth=0.9)
    ax.set_xlabel("Impact on Fake Probability (percentage points)\n← Real Signal   |   Fake Signal →")
    ax.set_title(title, fontsize=11)
    plt.tight_layout()
    return fig


def show_verdict_card(title: str, fake_prob: float, real_prob: float):
    st.markdown(f"#### {title}")
    if real_prob >= 0.5:
        st.success(f"✅ REAL NEWS ({real_prob * 100:.2f}% confidence)")
    else:
        st.error(f"🚨 FAKE NEWS ({fake_prob * 100:.2f}% confidence)")
    st.write(f"Real: **{real_prob * 100:.2f}%**")
    st.progress(max(0.0, min(1.0, real_prob)))
    st.write(f"Fake: **{fake_prob * 100:.2f}%**")
    st.progress(max(0.0, min(1.0, fake_prob)))


def run_rag_with_fallback(claim: str, api_key: str | None = None):
    res = evidence_rag.retrieve_and_rank_evidence(claim, factcheck_api_key=api_key)
    used_fallback = False

    if res["summary"]["total_found"] == 0:
        short_q = build_short_fallback_query(claim, max_words=5)
        if short_q and short_q.lower() != (res.get("query") or "").lower():
            retry = evidence_rag.retrieve_and_rank_evidence(short_q, factcheck_api_key=api_key)
            if retry["summary"]["total_found"] > 0 or retry["evidence"]:
                res = retry
                used_fallback = True
    return res, used_fallback


# Load models & metrics
mlp_model = load_mlp_model()
torch_mod, bert_tokenizer, bert_model, bert_error = load_transformer()
m1 = load_json(STAGE1_METRICS_PATH)
m2 = load_json(STAGE2_METRICS_PATH)

# Sidebar settings
with st.sidebar:
    st.header("⚙️ TruthLens Settings")
    st.write("**Active Pipeline**")
    st.write(f"- Stage 1 (MLP): {'✅ Ready' if mlp_model is not None else '❌ Missing'}")
    st.write(f"- Stage 2 (DistilBERT): {'✅ Ready' if bert_model is not None else '❌ Missing'}")
    st.write("- Stage 3 (Word XAI): ✅ Ready")
    st.write(f"- Stage 4 (Live RAG): {'✅ Ready' if RAG_AVAILABLE else '❌ Unavailable'}")
    st.write("- Stage 5 (HITL Log): ✅ Ready")  # api.py alag port 8000 par chalta hai
    st.divider()
    fc_api_key = st.text_input(
        "Google Fact Check API Key (Optional)",
        type="password",
        help="Bina key ke bhi Google News RSS se live verification chalti hai.",
    )
    st.caption(
        "Note: Live RAG web results retrieval-time snapshot hote hain; "
        "final high-stakes decisions mein human verification zaroori hai."
    )

st.title("🔍 TruthLens AI")
st.caption(
    "Hybrid Fake News Detection: MLP Baseline · DistilBERT Transformer · Word XAI · Live Evidence RAG · HITL Review"
)

if mlp_model is None and bert_model is None:
    st.error("Koi bhi trained model load nahi hua. `models/` folder check karo.")
    st.stop()

if bert_error:
    st.warning(f"DistilBERT load warning: {bert_error} (Stage 1 MLP active hai.)")
if not RAG_AVAILABLE:
    st.warning(f"evidence_rag import warning: {RAG_IMPORT_ERROR}")

tab1, tab2, tab3 = st.tabs([
    "🔎 Analyzer & Live Fact-Check",
    "📊 Model Comparison",
    "🗂️ Human Review Log",
])

with tab1:
    if "news_text" not in st.session_state:
        st.session_state["news_text"] = ""

    st.markdown("**Quick Viva Demo Samples (click to auto-fill):**")
    p1, p2, p3, p4 = st.columns(4)
    if p1.button("ISRO Satellite (Edge Case)"):
        st.session_state["news_text"] = (
            "ISRO successfully launched a new weather satellite into orbit today."
        )
    if p2.button("RBI Policy (Real)"):
        st.session_state["news_text"] = (
            "The Reserve Bank kept the benchmark interest rate unchanged citing inflation trends."
        )
    if p3.button("Lemon Water Hoax (Fake)"):
        st.session_state["news_text"] = (
            "SHOCKING: Drinking hot lemon water cures every type of cancer in 48 hours!"
        )
    if p4.button("WhatsApp Forward (Fake)"):
        st.session_state["news_text"] = (
            "WhatsApp will start charging 500 rupees monthly from midnight, forward to 10 groups!"
        )

    news_input = st.text_area(
        "News headline ya poora article yahan paste karo:",
        key="news_text",
        height=155,
        placeholder="Best results ke liye 2-3 sentences ya poora news article paste karein...",
    )

    c_opt1, c_opt2, c_opt3 = st.columns([1.4, 1.4, 1.2])
    with c_opt1:
        run_explain = st.checkbox("Stage 3: Explainable AI (XAI)", value=True)
    with c_opt2:
        run_rag = st.checkbox(
            "Stage 4: Live Evidence RAG",
            value=RAG_AVAILABLE,
            disabled=not RAG_AVAILABLE,
        )
    with c_opt3:
        explain_source = st.radio(
            "XAI model:",
            ["DistilBERT", "MLP Baseline"] if bert_model is not None else ["MLP Baseline"],
            horizontal=True,
        )

    if st.button("Analyze News", type="primary"):
        cleaned = clean_text(news_input)
        word_count = len(cleaned.split())

        if word_count == 0:
            st.warning("Pehle koi news text likho ya upar se sample button dabao!")
        else:
            result_bundle = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "raw_input": news_input.strip(),
                "cleaned": cleaned,
                "word_count": word_count,
                "mlp": None,
                "bert": None,
                "xai": None,
                "rag": None,
                "used_fallback": False,
                "hybrid": None,
                "primary_model_name": None,
            }

            if mlp_model is not None:
                f1, r1 = predict_mlp(mlp_model, cleaned)
                result_bundle["mlp"] = {"fake": f1, "real": r1, "label": "REAL" if r1 >= 0.5 else "FAKE"}

            if bert_model is not None:
                with st.spinner("DistilBERT analyze kar raha hai..."):
                    f2, r2 = predict_bert(torch_mod, bert_tokenizer, bert_model, cleaned)
                result_bundle["bert"] = {"fake": f2, "real": r2, "label": "REAL" if r2 >= 0.5 else "FAKE"}

            if result_bundle["bert"] is not None:
                primary_fake = result_bundle["bert"]["fake"]
                result_bundle["primary_model_name"] = "DistilBERT"
            else:
                primary_fake = result_bundle["mlp"]["fake"]
                result_bundle["primary_model_name"] = "MLP Baseline"

            if run_explain:
                with st.spinner("Stage 3: Word-level impact calculate ho raha hai..."):
                    if explain_source == "DistilBERT" and bert_model is not None:
                        exp_text, impacts = explain_bert(
                            torch_mod, bert_tokenizer, bert_model, cleaned
                        )
                    else:
                        exp_text, impacts = explain_mlp(mlp_model, cleaned)
                result_bundle["xai"] = {
                    "source": explain_source,
                    "text": exp_text,
                    "impacts": impacts,
                }

            if run_rag and RAG_AVAILABLE:
                with st.spinner("Stage 4: Live news & fact-check evidence fetch ho raha hai..."):
                    rag_res, used_fallback = run_rag_with_fallback(
                        cleaned, api_key=fc_api_key.strip() or None
                    )
                    hybrid = evidence_rag.compute_hybrid_verdict(primary_fake, rag_res)
                result_bundle["rag"] = rag_res
                result_bundle["used_fallback"] = used_fallback
                result_bundle["hybrid"] = hybrid

            st.session_state["last_analysis"] = result_bundle

    # Render saved analysis so feedback button clicks don't wipe results
    res_bundle = st.session_state.get("last_analysis")
    if res_bundle:
        if res_bundle["word_count"] < 15:
            st.info(
                "Note: Text-style models ISOT full news articles par trained hain. "
                "Short ya non-US headlines par style bias ho sakta hai — isliye neeche Live Evidence check zaroor dekhein."
            )

        # Stage 4 Hybrid Banner at the top for clarity
        if res_bundle["hybrid"] is not None:
            hv = res_bundle["hybrid"]
            status = hv["status"]
            banner_text = f"**🧭 Hybrid Verdict ({res_bundle['primary_model_name']} + Live RAG):** {hv['final_label']}\n\n{hv['reason']}"
            if status == "supported":
                st.success(banner_text)
            elif status == "refuted":
                st.error(banner_text)
            else:
                st.warning(banner_text)

        col1, col2 = st.columns(2)
        if res_bundle["mlp"] is not None:
            with col1:
                show_verdict_card(
                    "Stage 1: TF-IDF + MLP Baseline",
                    res_bundle["mlp"]["fake"],
                    res_bundle["mlp"]["real"],
                )
        if res_bundle["bert"] is not None:
            with col2:
                show_verdict_card(
                    "Stage 2: DistilBERT Transformer",
                    res_bundle["bert"]["fake"],
                    res_bundle["bert"]["real"],
                )

        if (
            res_bundle["mlp"] is not None
            and res_bundle["bert"] is not None
            and res_bundle["mlp"]["label"] != res_bundle["bert"]["label"]
        ):
            st.warning(
                "⚠️ **Model Disagreement:** Baseline MLP aur DistilBERT ne alag verdict diya hai. "
                "Aise cases ko Human-in-the-Loop review queue mein rakhna chahiye."
            )

        st.caption(f"Analyzed words (after cleaning): {res_bundle['word_count']}")

        # Stage 4 Evidence list
        if res_bundle["rag"] is not None:
            rag = res_bundle["rag"]
            s = rag["summary"]
            st.divider()
            st.subheader("🌐 Stage 4: Retrieved Live Evidence")
            q_note = f"**Search Query:** `{rag['query']}`"
            if res_bundle["used_fallback"]:
                q_note += " *(auto short-query fallback used)*"
            st.write(q_note)
            st.write(
                f"Found: **{s['total_found']}** | Relevant: **{s['relevant_count']}** | "
                f"Tier-1 Support: **{s['tier1_support']}** | Debunk Signals: **{s['debunk_count']}**"
            )

            if not rag["evidence"]:
                st.info(
                    s.get("fetch_error")
                    or "Is query ke liye koi strong matching live article nahi mila."
                )
            else:
                for idx, item in enumerate(rag["evidence"], start=1):
                    stance_badge = {
                        "refutes": "🚨 REFUTES",
                        "supports": "✅ SUPPORTS",
                        "mixed": "⚠️ MIXED",
                    }.get(item["stance"], item["stance"].upper())
                    with st.container(border=True):
                        c_left, c_right = st.columns([4, 1])
                        with c_left:
                            title_md = (
                                f"**{idx}. [{stance_badge}] {item['title']}**"
                            )
                            st.markdown(title_md)
                            meta = (
                                f"Source: **{item['source']}** ({item['tier']}) · "
                                f"Relevance: `{item['relevance']}` (cos={item['cosine_sim']}, overlap={item['overlap']})"
                            )
                            if item.get("published"):
                                meta += f" · {item['published']}"
                            st.caption(meta)
                            if item.get("textual_rating"):
                                st.write(f"Fact-check rating: **{item['textual_rating']}**")
                            if item.get("debunk_cues"):
                                st.caption(f"Debunk cues matched: {', '.join(item['debunk_cues'])}")
                        with c_right:
                            if item.get("link"):
                                st.markdown(f"[Open Source ↗]({item['link']})")

        # Stage 3 XAI
        if res_bundle["xai"] is not None:
            xai = res_bundle["xai"]
            st.divider()
            st.subheader(f"🧠 Stage 3: Explainable AI — {xai['source']}")
            st.write(
                "Har word ko hide karke dekha gaya ki Fake probability kitni badli "
                "(**Red** = Fake signal, **Green** = Real signal):"
            )
            if not xai["impacts"]:
                st.info("Is text mein enough informative words nahi mile explain karne ke liye.")
            else:
                ex_left, ex_right = st.columns([1.2, 1])
                with ex_left:
                    st.markdown(
                        render_highlighted_html(xai["text"], xai["impacts"]),
                        unsafe_allow_html=True,
                    )
                    if res_bundle["word_count"] > MAX_EXPLAIN_WORDS_TEXT:
                        st.caption(
                            f"Note: CPU speed ke liye pehle {MAX_EXPLAIN_WORDS_TEXT} words explain kiye gaye hain."
                        )
                with ex_right:
                    fig = plot_word_impacts(
                        xai["impacts"], f"Top Influential Words ({xai['source']})"
                    )
                    if fig is not None:
                        st.pyplot(fig)
                        plt.close(fig)
                    else:
                        st.info(
                            "Model bahut confident hai — kisi ek single word ko hatane se score zyada nahi badla."
                        )

        # Human-in-the-Loop Feedback Panel
        st.divider()
        st.subheader("📝 Human-in-the-Loop (HITL) Feedback")
        st.caption(
            "Kya final verdict sahi laga? Ise log karke aage bias audit & retraining dataset mein use kiya ja sakta hai."
        )
        reviewer_note = st.text_input(
            "Optional note (e.g., entity mismatch, missing context, satire):",
            key="hitl_note",
        )
        fb1, fb2, fb3 = st.columns(3)
        chosen_label = None
        if fb1.button("✅ Verdict Sahi Hai"):
            chosen_label = "Correct"
        if fb2.button("❌ Verdict Galat Hai"):
            chosen_label = "Incorrect"
        if fb3.button("🟡 Human Review Needed"):
            chosen_label = "Needs Review"

        if chosen_label:
            append_feedback_row({
                "timestamp": res_bundle["timestamp"],
                "text_preview": res_bundle["cleaned"][:200],
                "mlp_verdict": res_bundle["mlp"]["label"] if res_bundle["mlp"] else "",
                "mlp_fake_prob": f"{res_bundle['mlp']['fake']:.4f}" if res_bundle["mlp"] else "",
                "bert_verdict": res_bundle["bert"]["label"] if res_bundle["bert"] else "",
                "bert_fake_prob": f"{res_bundle['bert']['fake']:.4f}" if res_bundle["bert"] else "",
                "hybrid_verdict": res_bundle["hybrid"]["final_label"] if res_bundle["hybrid"] else "",
                "rag_query": res_bundle["rag"]["query"] if res_bundle["rag"] else "",
                "reviewer_label": chosen_label,
                "reviewer_note": reviewer_note.strip(),
            })
            st.success(f"Feedback saved (`{chosen_label}`) → `data/feedback_log.csv`")

with tab2:
    st.subheader("Side-by-Side Test Set Comparison (Same 7,819 Articles)")

    rows = []
    if m1:
        rows.append({
            "Model": "Stage 1: TF-IDF + MLP",
            "Train / Val / Test": f"{m1.get('train_size', '-')} / - / {m1.get('test_size', '-')}",
            "Accuracy": f"{m1['accuracy'] * 100:.2f}%",
            "Precision": f"{m1['precision'] * 100:.2f}%",
            "Recall": f"{m1['recall'] * 100:.2f}%",
            "F1-Score": f"{m1['f1_score'] * 100:.2f}%",
            "ROC-AUC": f"{m1['roc_auc']:.4f}",
        })
    if m2:
        rows.append({
            "Model": f"Stage 2: {m2.get('model_name', 'DistilBERT')}",
            "Train / Val / Test": (
                f"{m2.get('train_size', '-')} / {m2.get('val_size', '-')} / {m2.get('test_size', '-')}"
            ),
            "Accuracy": f"{m2['accuracy'] * 100:.2f}%",
            "Precision": f"{m2['precision'] * 100:.2f}%",
            "Recall": f"{m2['recall'] * 100:.2f}%",
            "F1-Score": f"{m2['f1_score'] * 100:.2f}%",
            "ROC-AUC": f"{m2['roc_auc']:.4f}",
        })

    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)

    cm1, cm2 = st.columns(2)
    with cm1:
        if os.path.exists(STAGE1_CM_PATH):
            st.image(STAGE1_CM_PATH, caption="Stage 1: MLP Confusion Matrix", width=390)
    with cm2:
        if os.path.exists(STAGE2_CM_PATH):
            st.image(STAGE2_CM_PATH, caption="Stage 2: DistilBERT Confusion Matrix", width=390)

    st.info(
        "**Key Research Finding (Viva Point):** ISOT test set par DistilBERT ne **99.83% accuracy** aur "
        "**0.9985 F1-score** achieve kiya (total errors 100 se 13 tak kam), lekin short Indian headline "
        "(*ISRO satellite launch*) ko unfamiliar style ki wajah se Fake bola. **Stage 4 Live Evidence RAG** "
        "aur **HITL review log** isi generalization gap ko handle karne ke liye add kiye gaye hain."
    )

    st.markdown(
        "**System Architecture Summary:** `Input Text` → `Cleaning` → "
        "`Stage 1 MLP + Stage 2 DistilBERT` → `Stage 3 Leave-One-Word-Out XAI` + "
        "`Stage 4 Google News RSS / Fact Check API RAG` → `Hybrid Verdict Fusion` → "
        "`Stage 5 HITL Feedback Log (data/feedback_log.csv)`"
    )

with tab3:
    st.subheader("Human-in-the-Loop Review Log")
    fb_df = load_feedback_df()
    if fb_df.empty:
        st.info(
            "Abhi koi feedback entry saved nahi hai. **Analyzer** tab mein kisi news ko analyze karke "
            "`Correct / Incorrect / Needs Review` button dabao — yahan live table dikhegi."
        )
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Reviewed", len(fb_df))
        c2.metric("Correct", int((fb_df["reviewer_label"] == "Correct").sum()))
        c3.metric("Incorrect", int((fb_df["reviewer_label"] == "Incorrect").sum()))
        c4.metric("Needs Review", int((fb_df["reviewer_label"] == "Needs Review").sum()))
        st.dataframe(fb_df.iloc[::-1], hide_index=True)
        st.download_button(
            "Download feedback_log.csv",
            data=fb_df.to_csv(index=False).encode("utf-8"),
            file_name="truthlens_feedback_log.csv",
            mime="text/csv",
        )