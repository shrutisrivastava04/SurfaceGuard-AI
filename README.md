# SurfaceGuard AI
### Industrial Surface Defect Detection using Deep Learning

SurfaceGuard AI is a computer vision project developed as part of the **DLGenAI programme**. It focuses on identifying and segmenting industrial surface defects at the pixel level using deep learning.

The project detects four defect categories: `defect_a`, `defect_b`, `defect_c`, and `defect_d`.

## Dataset

| Attribute | Details |
|---|---|
| Training images | 11,393 |
| Test images | 3,000 |
| Image dimensions | 800 × 128 |
| Defect categories | 4 |
| Annotation format | Run-Length Encoding (RLE) |

## Methodology

The project follows these stages:

1. **EDA:** Analysing defect distribution, class imbalance, defect co-occurrence and image characteristics.
2. **Preprocessing:** RLE decoding, mask generation, image transformations and augmentation.
3. **Training:** Training three segmentation architectures.
4. **Evaluation:** Comparing models using validation and held-out metrics.
5. **Inference:** Generating segmentation masks, applying thresholds and combining predictions.
6. **Submission:** RLE encoding and generating the Kaggle submission file.

## Models Implemented

| Model | Initialisation | Epochs |
|---|---|---:|
| SegFormer-B3 | ADE20K pretrained | 12 |
| SMP U-Net (ResNet34) | ImageNet pretrained | 10 |
| Custom Residual U-Net | Trained from scratch | 24 |

The ensemble combines predictions from all three architectures.

## Addressing Class Imbalance

The dataset contains significantly fewer samples of certain defects, particularly `defect_b`.

The following techniques are used:

- WeightedRandomSampler for balanced sampling.
- Class-weighted focal loss.
- Foreground Dice loss.
- Hard-negative loss to reduce false positives.

## Results

| Model | Validation Proxy | Held-out Proxy |
|---|---:|---:|
| SegFormer-B3 | **0.7606** | **0.7586** |
| SMP U-Net (ResNet34) | 0.6746 | 0.6698 |
| Scratch Residual U-Net | 0.5205 | N/A |

SegFormer-B3 achieved the best individual model performance among the three architectures.

## Tech Stack

- **Language:** Python
- **Deep Learning:** PyTorch
- **Models:** SegFormer, U-Net, ResNet34
- **Libraries:** NumPy, Pandas, OpenCV, Albumentations, Scikit-learn
- **Visualisation:** Matplotlib
- **Experiment Tracking:** Weights & Biases
- **Platform:** Kaggle

## Repository Structure

```text
surfaceguardAI-dlgenai-project/
├── README.md
├── notebook/
├── report/
├── app.py
├── requirements.txt
├── models.py
├── milestone-1.ipynb
├── milestone-2.ipynb
├── milestone-3.ipynb
├── milestone-4.ipynb
└── milestone-5.ipynb
```

## Future Improvements

- Improve segmentation of rare defect categories.
- Experiment with stronger augmentation strategies.
- Optimise ensemble weights and prediction thresholds.
- Improve inference efficiency and generalisation.

## Deployment

Deployed at Streamlit: https://surfaceguard-ai-ss21.streamlit.app/

## Deployed App Demo

<img width="301" height="272" alt="image" src="https://github.com/user-attachments/assets/2c5b73cf-57cc-4b27-9e41-49024f0040de" />

## Author

**Shruti Srivastava**

AI/ML | Deep Learning | Computer Vision | Data Science
