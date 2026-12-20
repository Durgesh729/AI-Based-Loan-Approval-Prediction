# LoanApprovalSystem — Complete Project Understanding & Study Guide

> **Purpose of this file (`read.md`):** This document gives a complete, accurate overview of the entire **AI-Based Loan Approval System** — what is **currently built and running**, how every file and ML step works, and what is **planned next** for the **Intelligent Document Processing (IDP)** module. You can paste this file into ChatGPT or use it directly as a study guide.

---

## 1. High-Level Overview & Tech Stack

### What This Project Does
- **Current System (Implemented):** A web application where a user enters loan applicant details into a 3-step form (or sends JSON to an API), and a trained Machine Learning model predicts **Loan Approved** or **Loan Rejected** along with an approval probability percentage.
- **Upcoming Enhancement (Planned — Module 1: IDP):** Transform the app from manual-only typing into a **document-driven** workflow where applicants upload a **Salary Slip**, **Bank Statement**, or **PAN Card** (PDF/JPG/PNG). The system runs image preprocessing + EasyOCR + classification + Regex/LLM extraction + Pydantic validation, lets the user review/correct fields, and transfers verified values into the existing loan prediction pipeline.

### Implemented Tech Stack (Strict Rule: NO Streamlit)
> **Important Constraint:** Even if any external prompt mentions Streamlit, this project **does NOT use Streamlit**. Everything runs on **FastAPI + Jinja2 HTML/CSS/JavaScript + Scikit-Learn**.

| Layer | Technology / Library | Purpose in Project |
| :--- | :--- | :--- |
| **Backend Web Framework** | FastAPI (`0.135.1`) + Uvicorn (`0.49.0`) | Serves web pages and REST API endpoints |
| **Frontend / Templates** | Jinja2 (`3.1.5`) + HTML/CSS/Vanilla JS | Renders `index.html` (3-step wizard) and `result.html` |
| **Form & Upload Parsing** | `python-multipart` (`0.0.32`) | Reads HTML `<form>` submissions (and upcoming file uploads) |
| **Validation / Schemas** | Pydantic (`2.12.5`) | Validates API JSON requests (`LoanData`) and upcoming IDP JSON schemas |
| **Machine Learning** | Scikit-learn (`1.6.1`), Pandas (`2.3.1`), NumPy (`2.2.2`) | Data handling, `LabelEncoder`, `RandomForestClassifier` |
| **Model Persistence** | Joblib (`1.4.2`) | Saves (`dump`) and loads (`load`) trained model & encoders |
| **Environment** | Python `3.13.6` | Active runtime environment |

---

## 2. Current Repository Structure (What Exists Today)

```text
LoanApprovalSystem/
├── app.py                   # FastAPI server: loads model/encoders, serves UI & prediction routes
├── train_model.py           # Trains RandomForestClassifier on dataset/train.csv & saves .pkl files
├── predict.py               # Standalone CLI test script using hardcoded numeric inputs
├── requirements.txt         # Currently lists 8 core dependencies
├── read.md                  # This complete project overview & study guide
├── README.md                # Basic repo readme (note: contains older template notes like Flask/Streamlit)
├── step1.txt                # User's study notes: how the ML model was built & saved
├── step2.txt                # Detailed study notes: how FastAPI & Jinja2 templates work
├── step3.txt                # Beginner-friendly guide: how the planned IDP pipeline will work
├── .gitignore               # Currently ignores Model/loan_model.pkl
├── dataset/
│   └── train.csv            # Training dataset (58,645 rows, 13 columns)
├── Model/
│   ├── loan_model.pkl       # Trained RandomForestClassifier (200 trees)
│   ├── home_encoder.pkl     # LabelEncoder for person_home_ownership
│   ├── intent_encoder.pkl   # LabelEncoder for loan_intent
│   └── grade_encoder.pkl    # LabelEncoder for loan_grade
├── templates/
│   ├── index.html           # 3-step dark-themed loan application wizard UI
│   └── result.html          # 3D tilt glassmorphic prediction result card UI
└── static/                  # Empty folder currently
```

> **Note:** An isolated `.kilo/worktrees/indispensable-quesadilla/` folder also exists in the workspace from an earlier worktree snapshot; the live running application uses the root files listed above.

---

## 3. How the Existing ML Pipeline Works (`train_model.py` & `Model/`)

### A. Dataset (`dataset/train.csv`)
- **Size:** `58,645` data rows (`58,646` lines including header), `13` columns.
- **Target column:** `loan_status` (`0`: 50,295 rows, `1`: 8,350 rows — imbalanced dataset).
- **Columns in `train.csv`:**
  1. `id`
  2. `person_age`
  3. `person_income`
  4. `person_home_ownership`
  5. `person_emp_length`
  6. `loan_intent`
  7. `loan_grade`
  8. `loan_amnt`
  9. `loan_int_rate`
  10. `loan_percent_income`
  11. `cb_person_default_on_file` *(dropped before training)*
  12. `cb_person_cred_hist_length`
  13. `loan_status` *(target label, separated into `y`)*

### B. Preprocessing & Feature Encoding
- `train_model.py` drops `["loan_status", "cb_person_default_on_file"]`, leaving **11 exact input features** in this order:
  1. `id` (int)
  2. `person_age` (int)
  3. `person_income` (float)
  4. `person_home_ownership` (str -> `home_encoder.pkl`)
  5. `person_emp_length` (float)
  6. `loan_intent` (str -> `intent_encoder.pkl`)
  7. `loan_grade` (str -> `grade_encoder.pkl`)
  8. `loan_amnt` (float)
  9. `loan_int_rate` (float)
  10. `loan_percent_income` (float)
  11. `cb_person_cred_hist_length` (int)

- **Saved `LabelEncoder` Classes** (alphabetical mapping assigned by Scikit-learn):
  - `home_encoder.pkl`: `['MORTGAGE', 'OTHER', 'OWN', 'RENT']` → `0, 1, 2, 3`
  - `intent_encoder.pkl`: `['DEBTCONSOLIDATION', 'EDUCATION', 'HOMEIMPROVEMENT', 'MEDICAL', 'PERSONAL', 'VENTURE']` → `0, 1, 2, 3, 4, 5`
  - `grade_encoder.pkl`: `['A', 'B', 'C', 'D', 'E', 'F', 'G']` → `0, 1, 2, 3, 4, 5, 6`

### C. Model Training & Serialization
- **Split:** `train_test_split(..., test_size=0.2, random_state=42)`
- **Algorithm:** `RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample", random_state=42, n_jobs=-1)`
  - Why Random Forest instead of Logistic Regression? (See `step1.txt`): handles non-linear feature interactions, does not require feature scaling, and `class_weight="balanced_subsample"` helps counter the 50,295 vs 8,350 class imbalance.
- **Evaluation Threshold in Training:** `train_model.py` computes `y_prob = model.predict_proba(X_test)[:, 1]` and tests `threshold = 0.42`.
- **Persistence:** `joblib.dump(...)` saves the trained model and 3 encoders permanently to disk inside `Model/` (**serialization**), so `app.py` and `predict.py` can load them into RAM at startup (**deserialization**) without retraining.

---

## 4. How the Current Web Application Works (`app.py` + `templates/`)

### A. Startup
When you run `uvicorn app:app --reload`:
1. FastAPI initializes `app = FastAPI()` and connects Jinja2 templates from `templates/`.
2. `joblib.load()` reads `loan_model.pkl`, `home_encoder.pkl`, `intent_encoder.pkl`, and `grade_encoder.pkl` into memory **once** at startup.

### B. Endpoints in `app.py`
1. **`GET /`**
   - Renders `templates/index.html` (the 3-step manual wizard).
2. **`POST /predict`** *(JSON REST API)*
   - Accepts JSON matching Pydantic `LoanData(BaseModel)` (all 11 fields).
   - Encodes `person_home_ownership`, `loan_intent`, `loan_grade` using `.transform([...])[0]`.
   - Converts dict to 1-row `pd.DataFrame([input_data])`.
   - Runs `model.predict(input_df)` and `model.predict_proba(input_df)[0][1]`.
   - Returns JSON: `{"prediction": "Loan Approved" | "Loan Rejected", "approval_probability": <float>}`.
3. **`POST /predict_form`** *(HTML Form Endpoint)*
   - Reads 10 `Form(...)` fields submitted from `templates/index.html` and hardcodes `"id": 11111`.
   - Encodes the 3 string fields, runs `model.predict()` and `model.predict_proba()`.
   - Sets green (`#10b981`) for `"Loan Approved"` or red (`#f43f5e`) for `"Loan Rejected"`, rounds probability to percentage (`prob_percentage`), and renders `templates/result.html`.

### C. Frontend (`templates/index.html` & `templates/result.html`)
- **`index.html`:** Multi-step wizard split into:
  - **Step 1 (Personal Profile):** Annual Income (`₹`), Age slider (`18–100`), Home Ownership pills (`RENT`, `OWN`, `MORTGAGE`).
  - **Step 2 (Loan Request):** Requested Amount (`₹`), Primary Intent pills (`EDUCATION`, `MEDICAL`, `PERSONAL`, `VENTURE`), Employment Length slider (`0–40` years).
  - **Step 3 (Credit Profile):** Interest Rate slider (`1–25%`), Income Ratio DTI slider (`0.01–1.00`), Credit History Length slider (`0–30` years), Loan Grade pills (`A`, `B`, `C`, `D`).
  - **Live Sidebar:** Dynamically updates Requested Capital, Reported Income, Target Rate & DTI, and Completion Bar as the user types.
- **`result.html`:** Displays a 3D mouse-tilt card with the status badge (`Loan Approved` / `Loan Rejected`), formatted loan amount (`₹`), and AI Confidence Score (`{{ probability }}%`).

---

## 5. Important Technical Quirks & Observations in Existing Code

> Knowing these is super important both for studying and before extending the codebase:

1. **`loan_status` Target Meaning vs App Labels:**
   - In `dataset/train.csv`, rows with `loan_status == 1` have **lower** mean income (`~48,225` vs `~66,673`), **higher** mean interest rate (`13.20%` vs `10.26%`), **higher** DTI (`0.244` vs `0.145`), and much higher rate in riskier grades (Grade `G` is `81.8%` `loan_status=1` vs Grade `A` `4.9%`). In the original dataset, `1` represents loan risk/default, whereas `app.py` and `predict.py` currently map `prediction[0] == 1` to `"Loan Approved"`.
   - When integrating IDP, we preserve the existing ML model behavior unless intentionally retrained/remapped.
2. **Threshold Difference (`0.42` vs `0.50`):**
   - `train_model.py` mentions `threshold = 0.42`, but `app.py` calls `model.predict(input_df)`, which uses Scikit-learn's default `0.50` probability cutoff.
3. **Directory Case Sensitivity (`Model/` vs `"model/"`):**
   - On disk the folder is `Model/` (capital `M`), while `app.py` and `predict.py` load `"model/..."`. Windows ignores case, but Linux/Docker would fail unless resolved safely.
4. **Currency & Data Scale Mismatch:**
   - `train.csv` contains USD-scale income/loan numbers (e.g., `35,000`–`70,000`), whereas `index.html` displays `₹` (INR) and placeholders like `850000`. Indian Salary Slips (`₹45,000/month = ₹5,40,000/year`) will reflect INR scale.
5. **Partial Categories in UI & Unseen Label Risk:**
   - `index.html` radio controls expose `RENT/OWN/MORTGAGE` (missing `OTHER`), `EDUCATION/MEDICAL/PERSONAL/VENTURE` (missing `DEBTCONSOLIDATION`, `HOMEIMPROVEMENT`), and grades `A–D` (missing `E/F/G`).
   - Calling `LabelEncoder.transform()` on an unseen category raises `ValueError`, and `app.py` uses `data.dict()` (deprecated in Pydantic v2 in favor of `model_dump()`).
6. **Outdated `README.md`:**
   - `README.md` still describes generic Kaggle loan fields (`Gender`, `Married`, `Property Area`) and mentions Flask/Streamlit, which do **not** match the actual FastAPI + `dataset/train.csv` implementation.

---

## 6. Planned Enhancement — Module 1: Intelligent Document Processing (IDP)

> **Status:** Planned & documented in `step3.txt` (code implementation proceeds phase-by-phase after review).

### End-to-End IDP Pipeline Architecture
```text
Document Upload (PDF/JPG/PNG in FastAPI + index.html "Document Intelligence")
  │
  ├──► PDF / Image Processing (PyMuPDF + Pillow + OpenCV: multi-page, grayscale, resize, threshold)
  │
  ├──► Standalone OCR Engine (EasyOCR: raw text + confidence scores + bounding boxes)
  │
  ├──► Document Classifier (Rule-based keywords → Salary Slip | Bank Statement | PAN Card | Unknown + manual override)
  │
  ├──► Information Extraction
  │      ├── Stage 1: Rule-based Python Regex & keyword line parsing (offline-safe backbone)
  │      └── Stage 2: Optional LLM JSON extraction (env-var API key, strict no-hallucination prompt)
  │
  ├──► Structured JSON & Schema Validation (Pydantic BaseModels; null for missing fields)
  │
  ├──► Data Validation (required fields, PAN/salary/date formats, low OCR confidence flags — never auto-fraud)
  │
  ├──► Human Review & Manual Correction in UI ("Transfer Verified Info to Loan Application")
  │
  └──► Existing Loan Prediction Pipeline (11-feature RandomForestClassifier + manual form fallback)
```

### Planned Module Layout
- `modules/document_processing/`:
  - `upload.py` — file type/size/signature validation, private UUID temp storage (never inside `static/`)
  - `pdf_processor.py` — PyMuPDF (`fitz`) multi-page PDF to image conversion
  - `image_processor.py` — Pillow + OpenCV grayscale, resizing, denoising, thresholding
  - `ocr_engine.py` — standalone EasyOCR wrapper (strictly separated from extraction)
  - `document_classifier.py` — keyword scoring classifier + confidence indicator + Unknown handling
  - `information_extractor.py` — Stage 1 Regex extractors + Stage 2 optional LLM extractor
  - `schemas.py` — Pydantic schemas (`SalarySlipData`, `BankStatementData`, `PanCardData`)
  - `data_validator.py` — field validation + OCR confidence flags + future cross-document check hooks
- `modules/loan_prediction/`:
  - `preprocessing.py` & `prediction.py` — clean reusable inference logic preserving `Model/loan_model.pkl`
- `data/sample_documents/` — synthetic documents with fictional identities (no real PII)
- `outputs/extracted_text/` & `outputs/structured_data/` — local processing outputs
- `tests/` — `test_ocr.py`, `test_extraction.py`, `test_validation.py` (`pytest`)

### How Documents Map to Existing 11 ML Features
| ML Feature (`Model/loan_model.pkl`) | Source in IDP Pipeline |
| :--- | :--- |
| `person_income` | Derived from Salary Slip (`monthly_salary * 12`) + verified by user |
| `person_age` | Derived from PAN Card (`date_of_birth`) + verified by user |
| `loan_percent_income` | Auto-computed (`loan_amnt / person_income`) when loan amount is entered |
| `person_home_ownership`, `person_emp_length`, `loan_intent`, `loan_grade`, `loan_amnt`, `loan_int_rate`, `cb_person_cred_hist_length` | Filled/edited manually in existing 3-step form (`templates/index.html`) |
| `id` | Assigned automatically (`11111` or generated request ID) |

### 4-Phase Rollout Plan
1. **Phase 1:** Dependency check (`PyMuPDF`, `easyocr`), secure upload (`upload.py`), PDF/image processing, standalone EasyOCR, initial **Document Intelligence** upload/preview/raw-text UI in `index.html`, and `test_ocr.py`.
2. **Phase 2:** Rule-based document classifier + manual override, Stage 1 Regex extraction, Pydantic JSON schemas, and document-level validation table.
3. **Phase 3:** Optional LLM Stage 2 extraction (via `.env`), comparison with Regex extraction, and editable manual correction UI.
4. **Phase 4:** Integration button transferring verified document fields into the existing FastAPI + Random Forest pipeline, end-to-end testing with synthetic docs + accuracy metrics, and updating `README.md` / `requirements.txt`.

---

## 7. Quick Study & ChatGPT Prompting Guide

### Key Concepts to Understand in This Project
1. **ML Training vs Inference:** `fit_transform()` runs once during training (`train_model.py`); `transform()` runs on live user input (`app.py`) using the exact saved `LabelEncoder` objects.
2. **Serialization vs Deserialization:** `joblib.dump()` saves trained objects permanently to disk; `joblib.load()` restores them into RAM when FastAPI starts.
3. **Why OCR & Extraction Are Separate:** `ocr_engine.py` only reads raw pixels into text + confidence + bounding boxes; `information_extractor.py` parses meaning from text. Keeping them separate makes debugging and swapping engines easy.
4. **Why Pydantic Is Used Twice:** Once for incoming `/predict` JSON (`LoanData`) and again in IDP (`schemas.py`) so extracted document JSON always has strict types and `null` instead of guessed values.
5. **Human-in-the-Loop Safety:** OCR and Regex/LLM outputs are always validated and manually confirmed before calling `model.predict()`.

### Useful Prompts If Studying This With ChatGPT
- *"Read `read.md`. Explain the exact data flow from `templates/index.html` through `app.py` into `loan_model.pkl`, including how the 3 LabelEncoders work."*
- *"Based on `read.md`, quiz me on why Random Forest was chosen over Logistic Regression here and what the `loan_status` vs `app.py` label mismatch means."*
- *"Using the architecture in `read.md`, walk me through how Phase 1 (Upload -> PyMuPDF -> OpenCV -> EasyOCR) works inside FastAPI without using Streamlit."*
