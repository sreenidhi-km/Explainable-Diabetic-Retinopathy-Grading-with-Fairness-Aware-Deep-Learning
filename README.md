# Explainable Diabetic Retinopathy Grading with Fairness-Aware Deep Learning

A comprehensive deep learning pipeline for automated diabetic retinopathy (DR) grading from retinal fundus images, emphasizing explainability, fairness, and clinical applicability. This project implements a full end-to-end workflow from data preparation to external validation, designed for real-world medical deployment.

## Key Features

### 🔬 Advanced Preprocessing
Implements Ben Graham's Kaggle-winning Gaussian Difference method combined with CLAHE (Contrast Limited Adaptive Histogram Equalization) to handle challenging cases including elderly patients with lens yellowing, cataracts, and varying skin pigmentation levels.

### 🧠 EfficientNet-B3 Architecture
Leverages transfer learning with EfficientNet-B3, optimized for medical imaging with Quadratic Weighted Kappa loss function. Achieves competitive performance with inference times under 200ms on GPU.

### 🎯 Triple XAI Framework
Provides comprehensive model interpretability through three complementary explainability methods:
- **GradCAM:** Regional attention visualization showing where the model focuses
- **Integrated Gradients:** Pixel-level attribution with theoretical guarantees
- **LIME:** Model-agnostic superpixel explanations for clinical validation

### ⚖️ Fairness Audit
Includes pigmentation-stratified performance analysis to detect and mitigate demographic bias. Computes Equalized Odds and Demographic Parity metrics to ensure equitable performance across patient populations—a critical requirement for medical AI regulatory compliance.

### 📊 Robust Evaluation
Features Test-Time Augmentation (TTA) for improved prediction stability, sealed test set evaluation, and external validation protocols to assess model generalizability.

## Pipeline Structure

| Notebook | Description |
|----------|-------------|
| `01_data_preparation.ipynb` | Data preparation with stratified splits and duplicate detection (pHash) |
| `02_preprocessing.ipynb` | Age-invariant preprocessing for diverse patient populations |
| `03_model_training.ipynb` | Model training with curriculum learning and kappa optimization |
| `04_evaluation_gradcam.ipynb` | Evaluation with GradCAM visualizations |
| `05_xai_advanced.ipynb` | Advanced XAI with Integrated Gradients and LIME |
| `06_fairness_audit.ipynb` | Comprehensive fairness auditing |
| `07_external_validation.ipynb` | External validation on independent datasets |

## Installation

```bash
# Clone the repository
git clone https://github.com/sreenidhi-km/Explainable-Diabetic-Retinopathy-Grading-with-Fairness-Aware-Deep-Learning.git
cd Explainable-Diabetic-Retinopathy-Grading-with-Fairness-Aware-Deep-Learning

# Install dependencies
pip install -r requirements.txt
```

## Requirements

- Python 3.8+
- PyTorch 1.12+
- CUDA 11.0+ (for GPU acceleration)

## Technical Stack

- **Deep Learning:** PyTorch, timm (EfficientNet)
- **Image Processing:** OpenCV, Pillow, Albumentations
- **Machine Learning:** scikit-learn
- **Explainability:** LIME, Captum
- **Visualization:** Matplotlib, Seaborn
- **Data Processing:** Pandas, NumPy

## Usage

1. **Data Preparation:** Run `01_data_preparation.ipynb` to prepare your dataset with stratified splits
2. **Preprocessing:** Execute `02_preprocessing.ipynb` to apply Ben Graham's method and CLAHE
3. **Training:** Train the model using `03_model_training.ipynb`
4. **Evaluation:** Evaluate and visualize with `04_evaluation_gradcam.ipynb`
5. **Explainability:** Generate comprehensive explanations with `05_xai_advanced.ipynb`
6. **Fairness:** Audit for demographic bias using `06_fairness_audit.ipynb`
7. **Validation:** Perform external validation with `07_external_validation.ipynb`

## Results

The pipeline produces:
- Trained EfficientNet-B3 model weights
- GradCAM, Integrated Gradients, and LIME visualizations
- Comprehensive fairness audit reports
- External validation metrics

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Ben Graham's preprocessing method from the Kaggle Diabetic Retinopathy Detection competition
- APTOS 2019 Blindness Detection dataset
- EfficientNet architecture by Google Research

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{dr-explainable-fairness,
  author = {Sreenidhi KM},
  title = {Explainable Diabetic Retinopathy Grading with Fairness-Aware Deep Learning},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/sreenidhi-km/Explainable-Diabetic-Retinopathy-Grading-with-Fairness-Aware-Deep-Learning}
}
```
