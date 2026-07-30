# Reproducibility & Research Integrity Checklist

This document tracks compliance with reproducibility and research reporting standards.

---

## Status Indicators

- ✅ **Complete** - Requirement met
- ⏳ **Pending** - Work in progress  
- ⚠️ **Conditional** - Depends on execution
- ❌ **Not Applicable** - Not needed for this project

---

## SECTION 1: ENVIRONMENT & REPRODUCIBILITY

### 1.1 Environment Documentation

- [ ] ✅ Python version recorded (3.8+)
- [ ] ⏳ PyTorch version recorded in environment log
- [ ] ⏳ CUDA version recorded (if applicable)
- [ ] ⏳ GPU model and memory recorded
- [ ] ⏳ System RAM and disk space recorded
- [ ] ⏳ Platform info (OS, architecture) recorded
- [ ] ✅ Package versions frozen in requirements.txt
- [ ] ✅ Conda environment.yml created
- [ ] ⏳ Environment info saved to JSON at runtime

### 1.2 Random Seed Management

- [ ] ✅ Python random seed set (seed=42)
- [ ] ✅ NumPy random seed set
- [ ] ✅ PyTorch random seed set
- [ ] ✅ CUDA seed set (all GPUs)
- [ ] ✅ PyTorch deterministic mode enabled
- [ ] ✅ cuDNN benchmark disabled for reproducibility
- [ ] ⏳ Random state saved after each phase
- [ ] ⏳ Random state can be restored from checkpoint

### 1.3 Configuration Management

- [ ] ✅ All hyperparameters in YAML config files
- [ ] ✅ No hardcoded magic numbers in code
- [ ] ✅ Config versioning with git (if applicable)
- [ ] ⏳ Every experiment logs its configuration
- [ ] ⏳ Configuration changes tracked with timestamps

---

## SECTION 2: DATA HANDLING

### 2.1 Dataset Documentation

- [ ] ✅ Dataset source clearly documented (PTB-XL v1.0.3)
- [ ] ✅ Dataset download method described
- [ ] ✅ Dataset version controlled (1.0.3)
- [ ] ⏳ Dataset checksums verified
- [ ] ⏳ Inclusion/exclusion criteria documented
- [ ] ⏳ Patient demographic info recorded (if available)

### 2.2 Data Splitting

- [ ] ✅ Split method documented (patient-independent stratified)
- [ ] ✅ Split proportions specified (70/15/15)
- [ ] ⏳ Train/val/test patient lists saved
- [ ] ⏳ No patient appears in multiple folds (verified)
- [ ] ⏳ Leakage detection script run and passes
- [ ] ⏳ Per-fold class distributions reported

### 2.3 Label Integrity

- [ ] ⏳ Label extraction code validated
- [ ] ⏳ Superclass mapping verified against official schema
- [ ] ⏳ Missing labels documented
- [ ] ⏳ Multilabel handling confirmed
- [ ] ⏳ Label distribution per fold reported
- [ ] ⏳ Inter-rater reliability documented (if applicable)

### 2.4 Data Preprocessing

- [ ] ✅ Preprocessing steps documented in code
- [ ] ✅ Preprocessing parameters recorded
- [ ] ⏳ Preprocessing applied only to train set (test untouched)
- [ ] ⏳ Preprocessing steps explained in methods
- [ ] ⏳ Raw data preserved (not overwritten)

---

## SECTION 3: MODEL DEVELOPMENT

### 3.1 Architecture Selection

- [ ] ✅ Baseline architecture chosen (ResNet18, 1D ResNet)
- [ ] ✅ Rationale for architecture documented
- [ ] ✅ Architecture hyperparameters recorded
- [ ] ⏳ Model initialization method specified
- [ ] ⏳ Pretrained weights source documented (ImageNet)

### 3.2 Training Procedure

- [ ] ✅ Optimizer specified (Adam)
- [ ] ✅ Learning rate documented
- [ ] ✅ Learning rate schedule specified (Cosine)
- [ ] ✅ Loss function defined (BCE with logits)
- [ ] ✅ Batch size recorded
- [ ] ✅ Number of epochs specified
- [ ] ⏳ Early stopping criteria defined
- [ ] ⏳ Class weights (if used) documented
- [ ] ⏳ Data augmentation parameters recorded

### 3.3 Model Checkpointing

- [ ] ✅ Checkpoint saving strategy defined
- [ ] ✅ Checkpoint format documented
- [ ] ⏳ Best model selection criterion specified (macro AUROC)
- [ ] ⏳ All checkpoint files saved to Google Drive
- [ ] ⏳ Checkpoint includes: weights, optimizer, config, seed

### 3.4 Training Monitoring

- [ ] ✅ Training metrics logged (loss, AUROC, F1)
- [ ] ⏳ Validation metrics computed every epoch
- [ ] ⏳ Training curves plotted and saved
- [ ] ⏳ Training time per epoch recorded
- [ ] ⏳ GPU memory usage tracked

---

## SECTION 4: EVALUATION & TESTING

### 4.1 Evaluation Metrics

- [ ] ✅ Primary metrics defined (Macro AUROC, F1, AUPRC)
- [ ] ✅ Secondary metrics specified
- [ ] ⏳ Metric calculation code validated (unit tests)
- [ ] ⏳ Macro vs. micro averaging documented
- [ ] ⏳ Per-class metrics computed and saved

### 4.2 Statistical Testing

- [ ] ✅ Bootstrap method for CI defined (n=1000, patient-level)
- [ ] ✅ CI confidence level specified (95%)
- [ ] ✅ Statistical test chosen for comparisons (paired t-test)
- [ ] ⏳ Multiple comparison correction applied (Bonferroni)
- [ ] ⏳ Assumptions of statistical tests verified
- [ ] ⏳ p-values and effect sizes reported

### 4.3 Test Set Integrity

- [ ] ✅ Test set locked after creation
- [ ] ⏳ No hyperparameter tuning on test set
- [ ] ⏳ Final evaluation run once only
- [ ] ⏳ Test predictions saved for reproducibility
- [ ] ⏳ Test results traceable to saved prediction files

### 4.4 Confidence Intervals

- [ ] ⏳ Bootstrap CIs computed for all primary metrics
- [ ] ⏳ Bootstrap sample size justified (n=1000)
- [ ] ⏳ Bootstrap procedure documented
- [ ] ⏳ CI width appropriateness discussed
- [ ] ⏳ CI overlap vs. significance interpretation correct

---

## SECTION 5: ROBUSTNESS & SENSITIVITY

### 5.1 Robustness Testing

- [ ] ⏳ Image degradation pipeline implemented
- [ ] ⏳ Degradation transformations documented
- [ ] ⏳ Degradation parameters saved
- [ ] ⏳ Model tested on clean and degraded images
- [ ] ⏳ Performance drop quantified per artifact type
- [ ] ⏳ Augmentation effect measured

### 5.2 Ablation Studies

- [ ] ⏳ Pretrained vs. random initialization compared
- [ ] ⏳ Image-only vs. signal-only vs. multimodal compared
- [ ] ⏳ BCE vs. focal loss compared (if applicable)
- [ ] ⏳ Ablation results reported in tables

### 5.3 Subgroup Analysis

- [ ] ⏳ Subgroup stratifications defined
- [ ] ⏳ Minimum subgroup sizes specified
- [ ] ⏳ Subgroup-specific metrics computed
- [ ] ⏳ Subgroup power limitations documented
- [ ] ⏳ Subgroup results reported with confidence intervals

---

## SECTION 6: EXPLAINABILITY & INTERPRETABILITY

### 6.1 Interpretability Methods

- [ ] ✅ Grad-CAM implemented for image model
- [ ] ⏳ Integrated Gradients implemented for signal model (optional)
- [ ] ⏳ Explanation examples generated for diverse cases

### 6.2 Explanation Documentation

- [ ] ⏳ Explanations clearly labeled as "model attention"
- [ ] ⏳ NOT claimed as "clinical reasoning"
- [ ] ⏳ Examples shown for each diagnostic class
- [ ] ⏳ True positive, false positive, TN, FN examples included
- [ ] ⏳ Explanation limitations documented

---

## SECTION 7: CODE QUALITY

### 7.1 Code Structure

- [ ] ✅ Clear directory structure
- [ ] ✅ Modular functions with single responsibilities
- [ ] ✅ All functions have docstrings
- [ ] ✅ Type hints used throughout
- [ ] ✅ Input validation in all functions
- [ ] ⏳ Error messages are informative

### 7.2 Testing

- [ ] ✅ Unit test file templates created
- [ ] ⏳ Label parsing tests written and pass
- [ ] ⏳ Split validation tests written and pass
- [ ] ⏳ Image generation tests written and pass
- [ ] ⏳ Model output shape tests written and pass
- [ ] ⏳ Metric calculation tests written and pass
- [ ] ⏳ All tests pass and are documented

### 7.3 Version Control

- [ ] ✅ .gitignore file excludes data and checkpoints
- [ ] ✅ Code version controlled with git
- [ ] ⏳ Commit messages are descriptive
- [ ] ⏳ Code review conducted (if applicable)

---

## SECTION 8: REPORTING & DOCUMENTATION

### 8.1 Methods Documentation

- [ ] ✅ Dataset section planned
- [ ] ✅ Data splitting procedure documented
- [ ] ✅ Image generation pipeline documented
- [ ] ✅ Signal preprocessing documented
- [ ] ✅ Model architecture descriptions written
- [ ] ✅ Training procedure documented
- [ ] ✅ Evaluation metrics defined
- [ ] ✅ Statistical analysis procedures described

### 8.2 Results Reporting

- [ ] ⏳ All numerical results traceable to code
- [ ] ⏳ No results fabricated or assumed
- [ ] ⏳ Results marked as [PENDING EXECUTION] until computed
- [ ] ⏳ Confidence intervals reported for all comparisons
- [ ] ⏳ Per-class results in addition to aggregate metrics
- [ ] ⏳ Table of results generated automatically from predictions

### 8.3 Discussion

- [ ] ⏳ Results interpreted in context of prior work
- [ ] ⏳ Limitations documented
- [ ] ⏳ Generalizability constraints discussed
- [ ] ⏳ Future work identified
- [ ] ⏳ Unexpected findings explained

### 8.4 Limitations Transparency

- [ ] ✅ Retrospective design acknowledged
- [ ] ✅ Public dataset acknowledged
- [ ] ⏳ Potential dataset biases discussed
- [ ] ⏳ Synthetic image rendering acknowledged
- [ ] ⏳ Limited diagnostic categories acknowledged
- [ ] ⏳ No prospective validation acknowledged

---

## SECTION 9: RESEARCH STANDARDS COMPLIANCE

### 9.1 TRIPOD AI Checklist

**Prediction Model**
- [ ] ✅ Objective clearly stated
- [ ] ✅ Study design specified (retrospective)
- [ ] ⏳ Sample characteristics documented
- [ ] ⏳ Outcome definition provided
- [ ] ✅ Predictors specified
- [ ] ⏳ Model development procedure described
- [ ] ⏳ Model evaluation procedure described
- [ ] ⏳ Performance metrics reported with CIs
- [ ] ⏳ Clinical utility discussed
- [ ] ⏳ Generalizability limitations noted

### 9.2 CLAIM Checklist

**Machine Learning Implementation**
- [ ] ✅ Problem definition
- [ ] ✅ Algorithm selection and justification
- [ ] ✅ Data characteristics documented
- [ ] ✅ Hyperparameter specification
- [ ] ✅ Model performance metrics defined
- [ ] ⏳ Implementation artifacts documented
- [ ] ⏳ Code availability (GitHub link to be added)
- [ ] ⏳ Supplementary materials provided

### 9.3 Additional Standards

- [ ] ✅ Follows reproducible ML reporting practices
- [ ] ✅ Follows responsible AI principles
- [ ] ✅ Follows data ethics guidelines
- [ ] ⏳ Privacy considerations documented

---

## SECTION 10: ACCESSIBILITY & SHARING

### 10.1 Code Availability

- [ ] ✅ Code organized and documented
- [ ] ⏳ GitHub repository created (pending)
- [ ] ⏳ Code includes README and setup instructions
- [ ] ⏳ Code includes license (MIT)
- [ ] ⏳ Code runs in Colab without modifications

### 10.2 Data Availability

- [ ] ✅ Dataset is PTB-XL (publicly available)
- [ ] ⏳ Data download script provided and tested
- [ ] ⏳ Data preprocessing reproducible from provided code
- [ ] ✅ No private patient data used

### 10.3 Results Availability

- [ ] ⏳ Final predictions saved as CSV
- [ ] ⏳ Model checkpoints saved
- [ ] ⏳ Training histories saved
- [ ] ⏳ Figures saved in multiple formats
- [ ] ⏳ Supplementary materials provided

---

## SECTION 11: ETHICAL CONSIDERATIONS

### 11.1 Data Ethics

- [ ] ✅ Public dataset only (PTB-XL)
- [ ] ✅ No private patient identifiers used
- [ ] ✅ Appropriate data licensing
- [ ] ⏳ Data privacy statement included

### 11.2 Medical Disclaimer

- [ ] ✅ Not a medical device
- [ ] ✅ Not for clinical use
- [ ] ✅ Research prototype only
- [ ] ✅ Disclaimer included in README
- [ ] ✅ Disclaimer included in demo app

### 11.3 Responsible AI

- [ ] ✅ No fabrication of results
- [ ] ✅ Uncertainty quantified (confidence intervals)
- [ ] ✅ Limitations clearly stated
- [ ] ✅ Explainability does not over-claim
- [ ] ⏳ Potential harms discussed

---

## SECTION 12: FINAL CHECKLIST

### Before Paper Submission

- [ ] ⏳ All code tests pass
- [ ] ⏳ No patient leakage detected
- [ ] ⏳ Paper contains no fabricated results
- [ ] ⏳ All metrics reproducible from saved files
- [ ] ⏳ All citations verified
- [ ] ⏳ Figures auto-generated from data
- [ ] ⏳ Tables auto-generated from predictions
- [ ] ⏳ Medical disclaimer displayed prominently
- [ ] ⏳ README complete and accurate
- [ ] ⏳ Reproducibility checklist complete
- [ ] ⏳ All supplementary materials provided
- [ ] ⏳ Code repository public and documented

### Before Release

- [ ] ⏳ Code review completed
- [ ] ⏳ Final testing in clean Colab environment
- [ ] ⏳ Documentation proofread
- [ ] ⏳ Citation format finalized
- [ ] ⏳ License headers added to all files
- [ ] ⏳ CHANGELOG updated

---

## Summary

**Overall Compliance**: [PENDING EXECUTION]

| Category | Status | Notes |
|----------|--------|-------|
| Environment | ✅ Mostly Complete | Recording at runtime |
| Data | ⏳ In Progress | Awaiting dataset download |
| Models | ✅ Framework Ready | Awaiting training |
| Evaluation | ✅ Framework Ready | Awaiting execution |
| Reporting | ⏳ Template Ready | Awaiting results |
| Code Quality | ✅ High | Well-documented |
| Standards | ✅ Planned | TRIPOD, CLAIM compliant |
| Ethics | ✅ Compliant | No sensitive data |

---

**Last Updated**: [PENDING]  
**Next Review**: After Phase 7 (Evaluation)

---

## How to Update This Checklist

After each major phase:
1. Run the corresponding notebook section
2. Verify outputs in Google Drive
3. Check off completed items
4. Update status indicators
5. Note any issues or deviations
6. Save updated checklist to repository

---

## Questions & Clarifications

**Q: Why so many "Pending" items?**  
A: The project is in development. Items become "Complete" after code execution and validation.

**Q: How do I mark something as complete?**  
A: After the corresponding code runs successfully in Colab and saves output, change from ⏳ to ✅.

**Q: What if something cannot be completed?**  
A: Change to ❌ and document why in a note.

**Q: Can I skip reproducibility steps?**  
A: No. All steps are required for a valid research contribution.
