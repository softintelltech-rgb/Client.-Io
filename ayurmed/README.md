# AYURMED-SINGULARITY v5.0 — AI Tutor (BAMS 1st Prof, NCISM)

Streamlit app: Gemini-powered AI tutor with a local SQLite FTS5 vector DB (84 docs / 11,723 chunks), BYOK Gemini API key, 4-language support, portrait diagram generation and a 6-pillar MP4 explainer pipeline.

## Run locally

```bash
pip install -r Requirements.txt
sudo apt-get install -y $(cat Packages.txt)
streamlit run App.py
```

## Gemini API key

The app has a **"1. Gemini API Key (BYOK)"** section in the sidebar: every user can paste their own free key from [aistudio.google.com](https://aistudio.google.com). If left empty, it falls back to the owner's `GEMINI_API_KEY` environment variable / secret.

## Deploy on Hugging Face Spaces

1. Create a Space (SDK: **Streamlit**), push this folder's contents to the Space repo.
2. Optional: add `GEMINI_API_KEY` under Space **Settings > Variables and secrets** as the shared fallback key.
3. `Packages.txt` installs `ffmpeg` and `fonts-dejavu-core` at build time; `Requirements.txt` installs the Python deps.
4. The Space reads `ayurmed_vectordb.sqlite` from its root automatically.

## Android APK

`App.py` is a Python web app, so the APK is a WebView wrapper around the deployed URL.

1. Deploy the app (e.g. Hugging Face Space) and copy its public URL, e.g. `https://your-space.hf.space`.
2. Open `android/app/src/main/java/com/ayurmed/tutor/MainActivity.kt` and set `APP_URL` to that URL.
3. Open the `android/` folder in Android Studio, then **Build > Build Bundle(s)/APK(s) > Build APK(s)**.
4. The signed APK lands in `android/app/build/outputs/apk/` — install it on any Android 7.0+ device.

Alternatively, use an online wrapper service (e.g. Median.co) with the deployed Space URL.
