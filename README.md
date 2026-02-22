# 🇮🇹 Parafrasi Italiana

A Streamlit app that generates Italian paraphrases via **back-translation** (IT → EN → IT) using open-source [Helsinki-NLP/OPUS-MT](https://huggingface.co/Helsinki-NLP) models. No API keys required.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and connect your GitHub account.
3. Select this repo, branch, and `app.py` as the main file.
4. Click **Deploy**.

The first launch downloads ~300 MB of model weights; subsequent runs use the cached models.
