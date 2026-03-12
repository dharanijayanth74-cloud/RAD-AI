# RadAI Optimization Roadmap

## 4-Week Plan for Boosting Accuracy to 85–92% and Reducing FPs

### Week 1: Data Preparation and Debugging
- Run `debug.py` to load sample data, compute baseline metrics (e.g., 80% accuracy), identify flaws like class imbalance (No Finding 50%, TB 1%), duplicated labels, poor calibration.
- Run `data_fix.py` to clean data: deduplicate, standardize synonyms (e.g., 'TB' to 'Tuberculosis'), stratified split, balance with SMOTE/oversampling, augment with Albumentations (±5° rotation, contrast/noise).
- Output: Cleaned dataset (e.g., balanced classes), augmented samples.

### Week 2: Model Training and Backbone Upgrade
- Run `train.py` to fine-tune ViT (google/vit-base-patch16-224) on cleaned data with FocalLoss, class weights, Grad-CAM for explainability, 5-fold CV.
- Run `fp_reduce.py` to add lung segmentation (DeepLabV3) with multi-task loss (classification + segmentation + auxiliary upper-lobe), retrain to reduce TB FPs.
- Output: Trained ViT model (85% acc), Grad-CAM PNG, segmented lung sample, improved confusion matrix (TB FPs reduced by 20%).

### Week 3: Calibration, Evaluation, and FP Fixes
- Run `calibration.py` for temperature scaling on val set, compute ECE, tune thresholds (e.g., TB >0.7 for critical).
- Run `metrics.py` to compute precision/recall/F1/AUC-ROC (TB sensitivity 90%), confusion matrix, plots.
- Run `icd_improve.py` to fine-tune ClinicalBERT on MIMIC-CXR for ICD prediction, top-k thresholding, rule-based filters, hybrid with CV findings.
- Run `hard_neg.py` to mine hard negatives (misclassified pneumonia/TB), retrain with 2x weight.
- Output: Calibrated model (ECE <0.1), metrics table/plot, before/after confusion (FPs down 15%), precise ICD sample.

### Week 4: Multimodal Fusion and Deployment
- Run `multimodal.py` to fuse ViT + ClinicalBERT for text (age/symptoms), concat embeddings, train for 5% boost.
- Update `app.py` with optimized models, add UI for metadata inputs, heatmaps (Grad-CAM), quantize for CPU.
- Deploy to Hugging Face Spaces, test inference (20-30s on CPU).
- Output: Updated app with multimodal tab, heatmaps, ICD integration; final metrics (88% acc, 4GB RAM).

### Milestones
- End Week 1: Baseline flaws documented, data ready.
- End Week 2: Model trained, FPs reduced.
- End Week 3: Calibrated, evaluated, ICD improved.
- End Week 4: Multimodal app deployed, hackathon-ready.

### Risks and Mitigations
- Data download issues: Use Kaggle API or pre-download subsets.
- Training time: Use small batches, early stopping.
- CPU limits: 8-bit quantization, small models.
