# ECG Multimodal Research Project

## Comparing Image-Based, Signal-Based, and Multimodal Deep Learning Models for 12-Lead ECG Classification

**Status**: Development - Research code in progress  
**License**: MIT  
**Dataset**: PTB-XL (PhysioNet)

---

## ⚠️ Medical Disclaimer

**THIS IS A RESEARCH PROTOTYPE. IT IS NOT A MEDICAL DEVICE.**

This system is provided solely for research and educational purposes. It must NOT be used to:
- Diagnose, treat, or manage medical conditions
- Make clinical decisions
- Replace professional medical judgment
- Perform ECG interpretation for patient care

**Always consult qualified healthcare professionals for ECG interpretation and medical decision-making.**

---

## Project Overview

This project investigates whether deep learning models trained on rendered ECG images can classify clinically meaningful ECG abnormalities as effectively as models trained on original waveform signals, and whether multimodal fusion improves performance.

### Research Questions

1. **RQ1**: How accurately can a DL model classify major ECG diagnostic categories from 12-lead ECG images?
2. **RQ2**: How does image-based model compare with signal-based model on the same data?
3. **RQ3**: Does multimodal fusion improve classification performance?
4. **RQ4**: How robust is the image model to realistic quality degradation (blur, rotation, compression, etc.)?
5. **RQ5**: Can explainability techniques identify clinically relevant ECG regions?

### Hypotheses

- **H1**: Image-based model significantly outperforms majority baseline
- **H2**: Signal-based model outperforms image-based model on clean data
- **H3**: Multimodal fusion equals or exceeds unimodal models
- **H4**: Image degradation reduces performance, but augmentation mitigates this

---

## Quick Start (Google Colab)

### Step 1: Open Colab Notebook

1. Go to [Google Colab](https://colab.research.google.com)
2. Upload or create `ECG_Multimodal_Research.ipynb`
3. Connect to GPU runtime: **Runtime → Change runtime type → GPU (T4 or better)**

### Step 2: Run Setup Section

Execute the first notebook sections in order:
- **Section 1**: Environment setup and verification
- **Section 2**: Package installation
- **Section 3**: Mount Google Drive
- **Section 4-7**: Initialize configuration and tracking

### Step 3: Download Dataset

Run dataset download cells. The PTB-XL dataset (~14 GB uncompressed) will be downloaded from PhysioNet and stored in Google Drive.

```python
# The notebook will:
# - Check if dataset already exists
# - Download if missing
# - Verify integrity with checksums
# - Show download progress
```

### Step 4: Run Phases in Order

Follow the execution workflow documented in each notebook section.

---

## Project Structure

```
ecg_multimodal_research/
├── ECG_Multimodal_Research.ipynb    # Main Colab notebook
├── README.md                         # This file
├── REPRODUCIBILITY.md                # Reproducibility checklist
├── LICENSE                           # MIT License
│
├── configs/                          # Configuration files
│   ├── base.yaml                    # Default hyperparameters
│   ├── image_model.yaml
│   ├── signal_model.yaml
│   └── fusion_model.yaml
│
├── src/                             # Python source code
│   ├── config.py                    # Configuration management
│   ├── seed.py                      # Reproducibility utilities
│   ├── logging_utils.py             # Logging and progress tracking
│   │
│   ├── data/
│   │   ├── download_data.py         # PTB-XL download
│   │   ├── parse_labels.py          # Label extraction
│   │   ├── create_splits.py         # Patient-independent splits
│   │   ├── generate_ecg_images.py   # ECG rendering
│   │   ├── signal_preprocessing.py  # Signal normalization
│   │   └── verify_no_leakage.py     # Data leakage check
│   │
│   ├── models/                      # Neural network models
│   │   ├── image_model.py           # ResNet18, EfficientNet, ViT
│   │   ├── signal_model.py          # 1D CNNs, LSTMs
│   │   └── fusion_model.py          # Multimodal fusion
│   │
│   ├── training/                    # Training pipelines
│   │   ├── trainer.py               # Base trainer class
│   │   └── callbacks.py             # Early stopping, checkpointing
│   │
│   ├── evaluation/                  # Evaluation & metrics
│   │   ├── metrics.py               # AUROC, F1, AUPRC, etc.
│   │   ├── bootstrap_ci.py          # Confidence intervals
│   │   ├── statistical_tests.py     # Model comparison
│   │   ├── calibration.py           # Calibration curves
│   │   ├── robustness_tests.py      # Artifact degradation tests
│   │   └── build_paper_assets.py    # Generate tables & figures
│   │
│   ├── explainability/              # Model interpretability
│   │   ├── gradcam.py               # Grad-CAM visualization
│   │   └── integrated_gradients.py  # Signal model explanations
│   │
│   └── utilities/
│       ├── constants.py             # ECG labels, parameters
│       └── visualization.py         # Common plotting functions
│
├── data/                            # Data storage (in Google Drive)
│   ├── raw/                         # PTB-XL original files
│   ├── processed/                   # Processed metadata
│   ├── images/
│   │   ├── clean/                   # Clean rendered ECGs
│   │   └── degraded/                # Degraded ECG variants
│   └── splits/                      # Train/val/test splits
│
├── outputs/                         # Experiment outputs
│   ├── checkpoints/                 # Saved model weights
│   ├── predictions/                 # Model predictions (CSV)
│   ├── figures/                     # Publication-quality plots
│   ├── tables/                      # Results tables
│   └── logs/                        # Training logs
│
├── paper/                           # Research manuscript
│   ├── manuscript.md                # Markdown version
│   ├── manuscript.tex               # LaTeX version
│   ├── references.bib               # BibTeX citations
│   └── figures/                     # Paper figures
│
└── tests/                           # Unit tests
    ├── test_data_loading.py
    ├── test_label_parsing.py
    ├── test_models.py
    └── test_metrics.py
```

---

## Detailed Workflow

### Phase 1: Environment & Setup (30 min)
- [ ] Verify Python, PyTorch, CUDA
- [ ] Install all dependencies
- [ ] Mount Google Drive
- [ ] Create directory structure
- [ ] Initialize configuration and logging

### Phase 2: Dataset Download & Inspection (1 hour)
- [ ] Download PTB-XL from PhysioNet
- [ ] Parse metadata and labels
- [ ] Verify dataset integrity
- [ ] Generate label statistics
- [ ] Inspect class distributions

### Phase 3: Data Preparation (1-2 hours)
- [ ] Create patient-independent train/val/test splits
- [ ] Validate no patient leakage
- [ ] Handle multilabel examples
- [ ] Generate data summary tables
- [ ] Document exact patient counts per fold

### Phase 4: ECG Image Generation (2-3 hours)
- [ ] Render 12-lead ECG images from waveforms
- [ ] Generate both clean and degraded variants
- [ ] Validate image dimensions and content
- [ ] Visually inspect samples
- [ ] Create image metadata table

### Phase 5: Image Model Training (4-6 GPU hours)
- [ ] Train ResNet18 baseline
- [ ] Implement learning rate scheduling
- [ ] Enable mixed precision training
- [ ] Use early stopping
- [ ] Save checkpoints
- [ ] Log training history

### Phase 6: Signal Model Training (3-4 GPU hours)
- [ ] Train 1D CNN baseline
- [ ] Use same train/val/test splits as image model
- [ ] Save best checkpoint
- [ ] Generate validation metrics

### Phase 7: Evaluation (1 hour)
- [ ] Evaluate both models on frozen test set
- [ ] Calculate macro AUROC, F1, AUPRC
- [ ] Generate per-class metrics
- [ ] Compute 95% confidence intervals via bootstrapping
- [ ] Perform statistical comparison tests

### Phase 8: Multimodal Fusion (2-3 hours)
- [ ] Load pretrained image and signal encoders
- [ ] Implement feature concatenation fusion
- [ ] Train fusion layers
- [ ] Fine-tune encoders (optional)
- [ ] Compare against unimodal models

### Phase 9: Robustness Analysis (2-3 hours)
- [ ] Generate degraded ECG images
- [ ] Test model performance under:
  - Rotation
  - Blur
  - JPEG compression
  - Perspective distortion
  - Shadows
  - Cropping
  - Combined artifacts
- [ ] Compare trained-on-clean vs trained-with-augmentation

### Phase 10: Explainability (1-2 hours)
- [ ] Implement Grad-CAM for image model
- [ ] Generate explanations for diverse cases
  - True positives, false positives
  - True negatives, false negatives
- [ ] For each diagnostic class
- [ ] Create visualization plots

### Phase 11: Subgroup Analysis (1 hour)
- [ ] Analyze performance by:
  - Sex (if available)
  - Age groups
  - Recording characteristics
- [ ] Report subgroup sizes
- [ ] Note power limitations

### Phase 12: Paper Generation (1-2 hours)
- [ ] Auto-generate figures from predictions
- [ ] Auto-generate result tables
- [ ] Write manuscript sections
- [ ] Compile references
- [ ] Generate supplementary materials

---

## Key Implementation Details

### Data Configuration

**PTB-XL Dataset**
- 21,837 recordings from 18,885 patients
- Sampling frequency: 500 Hz (downsampled to 100 Hz for experiments)
- Duration: 10 seconds per recording
- 12 standard ECG leads
- Five diagnostic superclasses (NORM, MI, STTC, CD, HYP)
- Multilabel format (one recording may have multiple diagnoses)

### Train/Validation/Test Split

- **Method**: Patient-independent stratified split
- **Proportions**: 70% train, 15% val, 15% test
- **Stratification**: By diagnostic superclass
- **Guarantee**: No patient appears in more than one fold

### Model Architectures

**Image Model** (Primary: ResNet18)
- Input: 224×224 RGB ECG images
- Pretrained on ImageNet weights
- Output: 5 sigmoid probabilities (multilabel)
- Loss: Binary cross-entropy with logits
- Batch size: 32 (adaptive reduction if CUDA OOM)

**Signal Model** (Primary: 1D ResNet)
- Input: 12×1000 tensor (12 leads, 1000 samples at 100 Hz)
- Architecture: 1D residual convolution blocks
- Output: 5 sigmoid probabilities (multilabel)
- Loss: Binary cross-entropy with logits
- Batch size: 64

**Fusion Model**
- Image encoder → feature vector (512-dim)
- Signal encoder → feature vector (512-dim)
- Concatenate features
- 2-3 FC layers with dropout
- Output: 5 sigmoid probabilities

### Key Hyperparameters

| Parameter | Image | Signal | Fusion |
|-----------|-------|--------|--------|
| Batch size | 32 | 64 | 32 |
| Epochs | 20 | 25 | 15 |
| Learning rate | 1e-4 | 1e-3 | 1e-4 |
| Weight decay | 1e-4 | 1e-4 | 1e-4 |
| Optimizer | Adam | Adam | Adam |
| Scheduler | Cosine | Cosine | Cosine |
| Early stop patience | 5 | 5 | 5 |

### Evaluation Metrics

**Primary Metrics** (for model comparison)
- Macro AUROC (area under ROC curve, averaged across classes)
- Macro F1 score (harmonic mean precision/recall, averaged)
- Macro AUPRC (area under precision-recall curve, averaged)

**Secondary Metrics**
- Micro AUROC, Micro F1
- Per-class AUROC, AUPRC, precision, recall, specificity
- Balanced accuracy
- Hamming loss
- Subset accuracy
- Brier score
- Expected calibration error (ECE)

**Statistical Analysis**
- 95% confidence intervals via patient-level bootstrap (1000 iterations)
- Paired statistical tests for model comparison
- Multiple comparison corrections (Bonferroni, Holm)

---

## Reproducibility

### Reproducibility Checklist

- [ ] Python version recorded (3.8+)
- [ ] PyTorch version recorded
- [ ] CUDA version recorded (if applicable)
- [ ] Random seeds fixed in all libraries
- [ ] All hyperparameters in YAML config files
- [ ] Dataset version confirmed (PTB-XL 1.0.3)
- [ ] Environment info saved at start
- [ ] All model checkpoints include config and seed
- [ ] Training history logged as CSV
- [ ] Final predictions saved as CSV
- [ ] Test set locked (not accessed during training)
- [ ] No patient leakage between train/val/test
- [ ] All results reproducible from saved files
- [ ] Git commit hash recorded (if applicable)

### Seed Management

All randomness controlled via:

```python
# Python
random.seed(42)

# NumPy
np.random.seed(42)

# PyTorch
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

# Deterministic operations
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

### Hardware Recording

Every run records:
- GPU model and memory
- CUDA version
- Python version
- Package versions
- Training time per epoch
- Peak GPU memory usage

---

## Common Issues & Solutions

### Issue: CUDA Out of Memory

**Solution**: The notebook automatically reduces batch size:
```
Batch size: 32 → 16 → 8 → 4
```

If all options fail, switch to CPU mode (slower but works).

### Issue: Colab Session Timeout

**Solution**: 
- Checkpoints saved every epoch to Google Drive
- Resume training from latest checkpoint automatically
- Predictions saved incrementally
- No loss of progress

### Issue: Dataset Download Incomplete

**Solution**:
- Download is resumable
- Checksums validated
- Falls back to development mode (1000 samples) if full download fails
- Check Google Drive space (need ~20 GB free)

### Issue: Data Leakage Warning

**Solution**:
- Run `src/data/verify_no_leakage.py`
- Generates detailed leakage report
- Confirms no patient appears in multiple folds
- Trust the automated check

---

## Citation

If you use this code or dataset, please cite:

### Dataset
Wagner, P., Strodthoff, N., Bousseljot, R., Samek, W., & Schaeffter, T. (2020). 
PTB-XL: A large publicly available electrocardiography dataset (v1.0.3). 
*Scientific Data*, 7, 154. https://doi.org/10.1038/s41597-020-0495-6

### Code
[Your citation format when paper is published]

---

## License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file.

---

## Reporting & Compliance

This research follows reporting standards:
- **TRIPOD AI** (reporting standards for AI/ML)
- **CLAIM** (reporting standards for machine learning)
- Reproducible machine learning best practices

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for detailed compliance checklist.

---

## Contact & Support

For questions about this research project:
1. Check the detailed docstrings in source code
2. Review error messages carefully (they're detailed)
3. Consult [REPRODUCIBILITY.md](REPRODUCIBILITY.md)
4. Check Google Colab notebook comments

---

## Status & Disclaimer

**Current Status**: [DEVELOPMENT - CODE IN PROGRESS]

All numerical results are **[PENDING EXECUTION]** until the corresponding code cells have been run in Colab.

This is not a finished medical application. It is research code for academic investigation only.

---

## Version History

- **v0.1** - Initial setup and structure
- **v0.2** - Dataset download and parsing (pending)
- **v0.3** - Image generation (pending)
- **v0.4** - Model training (pending)
- **v0.5** - Evaluation and paper (pending)

---

**Last Updated**: 2024  
**Maintained By**: Research Team
