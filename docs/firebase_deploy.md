# Deploying the Mobile PWA on Firebase Hosting + Cloud Run

Because the backend uses **Python + OpenCV + Tesseract OCR + Scikit-Learn + SciPy**, it runs inside a Docker container on **Google Cloud Run**, while **Firebase Hosting** serves the installable Mobile-First PWA (`web/` + `assets/`) and proxies `/api/**` requests to Cloud Run.

> **Prerequisite:** Enable the **Blaze (pay-as-you-go)** plan on your Firebase project so Firebase Hosting can rewrite `/api/**` to Cloud Run.

---

## Step 1: Deploy the Python Backend Container to Cloud Run

From the repository root (with [Google Cloud CLI](https://cloud.google.com/sdk/docs/install) authenticated):

```bash
gcloud config set project YOUR_FIREBASE_PROJECT_ID

gcloud run deploy invoice-intelligence-api \
  --source . \
  --region us-central1 \
  --platform managed \
  --allow-unauthenticated \
  --memory 1Gi \
  --cpu 1 \
  --port 7860
```

---

## Step 2: Prepare the Static PWA Bundle (`firebase_public/`)

Run the Makefile helper (or Python one-liner) to assemble `web/` and `assets/` into `firebase_public/` without exposing Python source files or databases:

```bash
make firebase-prep
```

*(Or on Windows without `make`:)*
```powershell
python -c "import shutil, pathlib; dst=pathlib.Path('firebase_public'); shutil.rmtree(dst, ignore_errors=True); shutil.copytree('web', dst); shutil.copytree('web', dst/'static'); shutil.copytree('assets', dst/'assets')"
```

---

## Step 3: Deploy to Firebase Hosting

```bash
npx -y firebase-tools@latest login
npx -y firebase-tools@latest use YOUR_FIREBASE_PROJECT_ID
npx -y firebase-tools@latest deploy --only hosting
```

Your installable Mobile + Web PWA will be live at `https://YOUR_FIREBASE_PROJECT_ID.web.app`!
