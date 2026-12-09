PYTHON ?= python

.PHONY: setup install nltk-data init-db train run test dashboard pwa firebase-prep clean

setup: install nltk-data init-db train
	@echo "Setup complete. Run 'make test' or 'make dashboard'."

install:
	$(PYTHON) -m pip install -r requirements.txt

nltk-data:
	$(PYTHON) -c "import nltk; [nltk.download(p, quiet=True) for p in ('punkt', 'punkt_tab', 'wordnet', 'omw-1.4', 'stopwords', 'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng')]"

init-db:
	$(PYTHON) -m db.database

train:
	$(PYTHON) -m ml.train

run:
	$(PYTHON) main.py --input data/images --db data/invoices.db
	$(PYTHON) -m analysis.eda
	$(PYTHON) -m analysis.anomalies --persist

test:
	$(PYTHON) -m pytest -v

dashboard:
	$(PYTHON) -m streamlit run app.py

pwa:
	$(PYTHON) -m uvicorn api:app --host 0.0.0.0 --port 8000 --reload

firebase-prep:
	$(PYTHON) -c "import shutil, pathlib; dst=pathlib.Path('firebase_public'); shutil.rmtree(dst, ignore_errors=True); shutil.copytree('web', dst); shutil.copytree('web', dst/'static'); shutil.copytree('assets', dst/'assets')"

clean:
	$(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]"
	$(PYTHON) -c "import shutil; shutil.rmtree('.pytest_cache', ignore_errors=True)"
