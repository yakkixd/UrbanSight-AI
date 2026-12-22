.PHONY: test app collect train pipeline validate

test:
	python -m unittest discover -s tests -v

app:
	streamlit run src/app.py

# --- ML + validation workflow (needs internet; run in this order) ---
collect:           # download labelled training pixels (Sentinel-2 2021 + ESA WorldCover)
	python src/train_landcover.py collect --boundaries data/district.shp

train:             # fit on some districts, evaluate on unseen ones -> reports/ + models/
	python src/train_landcover.py train

pipeline:          # district statistics (long run; resumable)
	python src/pipeline.py --all --resume --use-model --worldcover

validate:          # compare against WorldCover -> reports/district_validation.*
	python src/validate.py
