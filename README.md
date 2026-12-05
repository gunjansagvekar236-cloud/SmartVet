# SmartVet

SmartVet is an educational prototype for AI-assisted animal health screening. It provides a dog skin scan, a species-selected image scan for cats, cattle, and birds, and a separate symptom-record matching page for several animal types.

> **For demonstration and veterinary review only.** SmartVet is not a diagnostic device and does not replace a veterinarian. Image scores are uncalibrated model outputs, not disease probabilities. If an animal is seriously ill or a contagious disease is suspected, contact a veterinarian or the relevant animal-health authority.

## What it can screen

| Page/model | Recognized image categories | Key limitation |
| --- | --- | --- |
| Dog skin scan | Invalid, Healthy, Mange, Ringworm, Skin Tumor, Ticks | Dog model only; `Invalid` rejection depends on the included training data and may still fail. |
| Cat species scan | Healthy, Dermatitis, Flea allergy, Ringworm, Scabies | Experimental; expanded candidate scored **66.1% accuracy on 112 held-out images**. No invalid-photo class. |
| Cattle species scan | Healthy, Foot-and-mouth, Lumpy skin | Three labels only; no invalid-photo class. |
| Bird species scan | Healthy, Coccidiosis, Newcastle disease, Salmonellosis | Four labels only; no invalid-photo class. Dataset labels are not skin-only. |
| Animal Health form | Similar-record labels for dogs, cats, cows, goats, horses, pigs, rabbits, sheep | Small CSV lookup/matcher, not a trained diagnostic model. Its match share is not a probability. |

Each image model is separate. The species scan page routes the image to the selected species model; choosing a species does not make the other species' model contribute to that prediction.

## Accuracy reporting

The combined image-system accuracy is `correct predictions across held-out test photos ÷ all held-out test photos included`. This is a pooled, test-count-weighted score. Per-species and per-class metrics must accompany it because a large category or species can hide poor results elsewhere.

The current cat, cattle, and bird data have test splits. The dog data has train/validation only, so a complete four-species held-out score is not currently available. The evaluation script reports a clearly marked **partial three-species score** when the dog test set is absent, and refuses to present it as the complete SmartVet score. Do not use training accuracy or validation accuracy as a substitute for an untouched test set.

Current measured partial result: **87.98% pooled accuracy (1,384/1,573 photos)** across cat, cattle, and bird test sets. The equal-species mean is **81.50%**. This excludes dogs and is not a full-project accuracy claim. The species results are cat 66.07%, cattle 87.89%, and bird 90.55%; the bird Newcastle disease class has only 56 test photos and 75.00% recall. See `reports/combined_species_accuracy.txt` for full class-level precision, recall, and F1.

The cat candidate's 66.1% score is a preliminary estimate from a single image-level split. Source-animal IDs were unavailable, so same-source leakage cannot be ruled out; the healthy and disease images also differ in framing. Review class-specific results in `models/cat_skin_five_class_expanded_evaluation.txt`. It should be described as experimental, not as veterinary-confirmed performance.

## Run locally on Windows

Clone the private repository first (GitHub may ask you to sign in):

```powershell
git clone https://github.com/gunjansagvekar236-cloud/SmartVet.git
cd SmartVet
```

Use Python 3.10 for the pinned TensorFlow 2.15 environment. Open PowerShell in the project folder and run:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
python -c "import secrets; print(secrets.token_hex(32))"
```

Put the generated random value after `SMARTVET_SECRET_KEY=` in `.env`. Then start the development server:

```powershell
python app.py
```

Open `http://127.0.0.1:5000`. Keep the PowerShell window open while using the app; press `Ctrl+C` to stop it. If activation is blocked, use `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that PowerShell window, then activate again.

The repository intentionally excludes image datasets, user uploads, local virtual environments, logs, and personal configuration. The runtime model files and small symptom CSV are included. Retraining requires the source image datasets and the matching train scripts; see `DATA_COLLECTION.md` for dog invalid-image guidance. Do not upload animal-owner personal information or photos without permission.

## Reproduce the combined image evaluation

From the project folder, with the dependencies installed:

```powershell
python evaluate_combined_accuracy.py
```

The script evaluates untouched test directories available for cat, cattle, and birds, saves detailed per-class results to `reports/combined_species_accuracy.txt`, and reports whether dog test data was available. To produce a valid four-species score, create a genuinely independent `dataset/test/<class>/` set for every dog class. Do not move images previously used for training or validation into the test set, and keep near-duplicates/source-animal photos together when splitting.

## Veterinarian review

Use `VETERINARY_REVIEW_CHECKLIST.md` to guide an independent review. The checklist is deliberately marked pending: only a qualified veterinarian can verify clinical content and suitability. Ask the reviewer to inspect the class definitions, triage rules, care text, example errors, and the way uncertainty is shown. Do not describe the application as professionally verified until that review is completed and documented.

## Project structure

```text
app.py                         Flask application
model.py, cattle_model.py, ... Species image-model wrappers
triage.py, care_guides.py      Triage and educational guidance
templates/                     Web pages
static/                        CSS, JavaScript, and static assets
models/                        Runtime model weights and cat evaluation
data/animal_disease_data.csv   Small tabular matcher dataset
evaluate_combined_accuracy.py  Pooled held-out evaluation
```
