# Dogs vs Cats Classification — CNN and VGG16

**CSCN8010 – Foundations of Machine Learning Frameworks | Practical Lab 3**  
**Author:** Zeynep Ozdemir

## Project Overview

This project compares a custom Convolutional Neural Network (CNN) trained from scratch with an ImageNet-pretrained VGG16 model for binary image classification. The objective is to investigate the effectiveness of transfer learning and fine-tuning when training data is limited.

## Dataset

The [Kaggle Dogs vs Cats dataset](https://www.kaggle.com/datasets/biaiscience/dogs-vs-cats) originally contains 25,000 labeled images. Following the course instructions, a balanced subset of 5,000 images is used.

| Split | Cats | Dogs | Total |
|---|---:|---:|---:|
| Training | 1,000 | 1,000 | 2,000 |
| Validation | 500 | 500 | 1,000 |
| Testing | 1,000 | 1,000 | 2,000 |
| **Total** | **2,500** | **2,500** | **5,000** |

## Methodology

- Exploratory data analysis: class distribution, sample images, image dimensions, formats, color modes and data quality.
- Image preprocessing: resizing to 150 × 150 pixels, batching and training-only data augmentation.
- Custom CNN: convolutional layers, max pooling, global average pooling, dropout and binary classification.
- VGG16: transfer learning with frozen ImageNet weights, followed by fine-tuning of the final convolutional block.
- Model selection: checkpoints and early stopping based on validation loss.
- Evaluation: held-out test accuracy, confusion matrices, precision, recall, F1-score, precision-recall curves and misclassified images.

## Results

| Metric | Custom CNN | VGG16 Transfer Learning |
|---|---:|---:|
| Test accuracy | 60.30% | **96.25%** |
| Precision | 72.10% | **97.15%** |
| Recall | 33.60% | **95.30%** |
| F1-score | 45.84% | **96.21%** |
| Incorrect predictions | 794 | **75** |

Precision, recall and F1-score in this table use the dog class as the positive class.

VGG16 improved test accuracy by 35.95 percentage points. Fine-tuning was also investigated, but the frozen transfer learning checkpoint was selected for final evaluation because it achieved the lowest validation loss.

## Project Structure

```text
FML-Lab3-Dogs-vs-Cats/
├── notebooks/
│   └── Lab3_Dogs_vs_Cats_Classification.ipynb
├── data/                 # Local datasets
├── models/               # Local model checkpoints
├── .gitignore
└── README.md
```

The datasets and trained model files are excluded from Git tracking.

## Getting Started

1. Clone this repository:
   ```bash
   git clone https://github.com/zozdemir2026/FML-Lab3-Dogs-vs-Cats.git
   cd FML-Lab3-Dogs-vs-Cats
   ```
2. Install the required Python libraries in a virtual environment:
   ```bash
   pip install tensorflow==2.21.0 numpy pandas matplotlib seaborn pillow scikit-learn jupyter
   ```
3. Download and extract the Kaggle dataset. Place the labeled JPG files directly in `data/kaggle_dogs_vs_cats/train/train/`, or adjust `original_dir` in the notebook to match your folder structure.
4. Open the [Jupyter notebook](notebooks/Lab3_Dogs_vs_Cats_Classification.ipynb) and run the cells in order, using `notebooks/` as the working directory. The notebook creates the prescribed subset and saves the model checkpoints locally. Internet access is required for the initial ImageNet weights download.

The experiment was conducted using Python 3.11.9 and TensorFlow 2.21.0 on a CPU.

## Conclusion

Transfer learning with VGG16 provided substantially better classification performance than the custom CNN, although it required more computational resources. Future improvements could include additional training data, alternative CNN architectures and more targeted fine-tuning.

## References

- [CSCN8010 course materials](https://github.com/CSCN8010/CSCN8010)
- [Keras VGG16 documentation](https://keras.io/api/applications/vgg/)
- [Scikit-learn model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)
