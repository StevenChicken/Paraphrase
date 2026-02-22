import streamlit as st
import torch
from transformers import MarianMTModel, MarianTokenizer

st.set_page_config(page_title="Parafrasi Italiano", page_icon="🇮🇹", layout="centered")


@st.cache_resource
def load_models():
    """Load the IT->EN and EN->IT MarianMT translation models."""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    it_en_name = "Helsinki-NLP/opus-mt-it-en"
    en_it_name = "Helsinki-NLP/opus-mt-en-it"

    tok_it_en = MarianTokenizer.from_pretrained(it_en_name)
    mod_it_en = MarianMTModel.from_pretrained(it_en_name).to(device)

    tok_en_it = MarianTokenizer.from_pretrained(en_it_name)
    mod_en_it = MarianMTModel.from_pretrained(en_it_name).to(device)

    return tok_it_en, mod_it_en, tok_en_it, mod_en_it, device


def back_translate(text, tok_it_en, mod_it_en, tok_en_it, mod_en_it, device,
                   num_beams=5, num_return=5):
    """Generate paraphrases via IT->EN->IT back-translation.

    Uses beam search with ``num_return_sequences`` to produce diverse English
    intermediates, then translates each one back to Italian.
    """
    # Step 1: Italian -> English (diverse beams)
    inputs = tok_it_en(text, return_tensors="pt", padding=True,
                       truncation=True, max_length=512).to(device)
    en_ids = mod_it_en.generate(
        **inputs,
        num_beams=max(num_beams, num_return),
        num_return_sequences=num_return,
        max_length=512,
    )
    en_texts = tok_it_en.batch_decode(en_ids, skip_special_tokens=True)

    # Step 2: English -> Italian (one best per English variant)
    inputs_back = tok_en_it(en_texts, return_tensors="pt", padding=True,
                            truncation=True, max_length=512).to(device)
    it_ids = mod_en_it.generate(**inputs_back, num_beams=5, max_length=512)
    it_texts = tok_en_it.batch_decode(it_ids, skip_special_tokens=True)

    # Deduplicate while preserving order; drop if identical to input
    seen = set()
    results = []
    for t in it_texts:
        t_norm = t.strip()
        if t_norm.lower() != text.strip().lower() and t_norm not in seen:
            seen.add(t_norm)
            results.append(t_norm)

    return results, en_texts


# ── UI ────────────────────────────────────────────────────────────────────────

st.title("🇮🇹 Parafrasi Italiana")
st.markdown(
    "Inserisci una frase in italiano e ottieni **parafrasi** generate tramite "
    "**back-translation** (IT → EN → IT) con i modelli open-source "
    "[Helsinki-NLP/OPUS-MT](https://huggingface.co/Helsinki-NLP)."
)

with st.spinner("Caricamento dei modelli di traduzione..."):
    tok_it_en, mod_it_en, tok_en_it, mod_en_it, device = load_models()

st.success(f"Modelli caricati (device: **{device}**)")

sentence = st.text_area("Frase in italiano", height=100,
                         placeholder="Es: Il gatto dorme sul divano.")

n = st.slider("Numero di parafrasi desiderate", min_value=1, max_value=10,
              value=5)

if st.button("Genera parafrasi", type="primary"):
    if not sentence.strip():
        st.warning("Inserisci una frase prima di continuare.")
    else:
        with st.spinner("Generazione in corso..."):
            paraphrases, en_intermediates = back_translate(
                sentence, tok_it_en, mod_it_en, tok_en_it, mod_en_it,
                device, num_beams=max(10, n * 2), num_return=max(10, n * 2),
            )

        if not paraphrases:
            st.info("Nessuna parafrasi diversa dall'originale trovata. "
                    "Prova con una frase piu lunga o diversa.")
        else:
            st.subheader("Parafrasi generate")
            for i, p in enumerate(paraphrases[:n], 1):
                st.markdown(f"**{i}.** {p}")

            with st.expander("Mostra traduzioni intermedie (EN)"):
                for i, en in enumerate(en_intermediates[:n], 1):
                    st.markdown(f"**{i}.** {en}")
