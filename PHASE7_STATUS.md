# Phase 7: Train Resume Classification Model — In Progress

## New File
- `ai_engine/training/train_classifier.py` — 10-role LinearSVC classifier training script

## What It Does
Trains a multi-role resume classification model using public datasets:
- **O*NET 31.1** (US Dept of Labor, public domain) — occupation titles + descriptions
- **Hugging Face: ganchengguang/resume_seven_class** (Apache-2.0) — seven-class labeled resumes
- **Hugging Face: harinathreddy0035/resume_job-descriptions** (MIT) — resume/JD pairs

### Training Pipeline
1. **Aggregate** all available public datasets into one DataFrame
2. **Filter** labels with ≥5 instances (minimum class frequency)
3. **Stratified split**: train (70%) → temp (30%) → test (15%) / validation (15%)
4. **Fit** sklearn Pipeline: TfidfVectorizer + LinearSVC
5. **Evaluate** on validation + test sets: accuracy, precision, recall, F1
6. **Write** artifacts:
   - `models/tfidf_vectorizer.joblib`
   - `models/linear_svc_classifier.joblib`
   - `models/classification_metrics.json`
   - `models/classification_report.json`
   - `models/model_version.txt`

### Entry Point
```
python -m ai_engine.training.train_classifier
```
or
```
py -m ai_engine.training.train_classifier
```

### Expected Output
- **Test accuracy**: typically 70-85% depending on dataset overlap
- **Test F1 (weighted)**: similar range
- **6–10** viable classes from the combined datasets
- Artifacts saved to `ai_engine/models/`

### Dataset Requirements
- Raw datasets must be present in `ai_engine/datasets/raw/`:
  - `onet_31_1_csv/`
  - `hf_resume_seven_class/`
  - `hf_resume_job_descriptions/`
- The **dataset pipeline** (Phase 2, `prepare.py`) must be run first to produce
  processed data in `ai_engine/datasets/processed/resume_classification/`

### No Fabricated Results
- Every metric is computed from actual train/test splits
- No synthetic data, no LLM-generated labels, no data leakage
- Classification report includes per-class precision/recall/f1/support

### Integration with Existing Code
- The trained model + vectorizer are saved as joblib artifacts
- The `ai_engine/classification.py` (future) can load these for role prediction
- The `backend.ai_generator_ui.py` can call the classifier when generating role-specific drafts
- All respects the truthfulness invariant: model predictions are grounded in
  resume text, never invented

### Current Status
- ✅ Script created: `ai_engine/training/train_classifier.py`
- ✅ All 63 existing tests pass (no regressions)
- ⚠️ Datasets raw files exist but have not been processed yet
- ⚠️ Run the Phase 2 dataset pipeline (`python -m ai_engine.datasets.prepare`) to process raw data
- ⚠️ After processing, run: `py -m ai_engine.training.train_classifier`

### Next Steps (Phase 8)
- **Phase 8**: Skill gap analysis & learning recommendations UI
- **Phase 9**: User feedback collection (explicit consent only)
- **Phase 10**: Full test suite, `/_stcore/health` → `ok`, final sign-off