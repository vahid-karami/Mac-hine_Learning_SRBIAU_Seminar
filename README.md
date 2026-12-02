# Generative Adversarial Networks (GAN) on Fashion-MNIST

Project for the **Machine Learning** seminar at Islamic Azad University, Science and Research Branch (SRBIAU), Faculty of Biomedical Engineering.

- **Student:** Vahid Karami
- **Instructor:** Dr. Akhbari
- **Topic:** Generative Adversarial Networks (GAN)

## Overview

A GAN is made of two neural networks trained against each other:

- **Generator (G):** takes random noise and produces fake samples.
- **Discriminator (D):** receives real and generated samples and predicts whether each one is real.

The two networks play a minimax game:

```
min_G max_D  V(D, G) = E_x[log D(x)] + E_z[log(1 - D(G(z)))]
```

As training goes on, the generator learns to produce samples the discriminator can no longer tell apart from real data, without ever seeing a real image directly.

This repository contains a notebook that builds a GAN step by step on the Fashion-MNIST dataset, first with a simple fully connected model and then with a Deep Convolutional GAN (DCGAN).

## Contents

| File | Description |
|------|-------------|
| `introduction-to-gans-on-fashion-mnist-dataset.ipynb` | Full notebook: theory, data preparation, simple GAN, DCGAN and results |

## Dataset

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist): 60,000 grayscale training images (28×28) of 10 clothing categories. Only the pixel values are used (labels are dropped). Pixels are scaled to the range **[-1, 1]** to match the `tanh` output of the generator.

## What the notebook does

### 1. Simple GAN (dense layers)

- **Generator:** noise vector (100) → Dense 512 → 256 → 128 → 784 → reshape to 28×28×1, with LeakyReLU and BatchNormalization.
- **Discriminator:** Dense 256 → 128 → 64 → 1 (sigmoid), with LeakyReLU and Dropout(0.5).
- **Training:** Adam optimizer, binary cross-entropy, 30 epochs, batch size 100.

Each batch is trained in two phases:
1. Train the discriminator on real images (label 1) and generated images (label 0).
2. Freeze the discriminator and train the combined `G → D` model on noise with label 1, so the generator learns to fool the discriminator.

**Result:** the generator falls into **mode collapse** and produces almost only one type of item (shirts).

### 2. DCGAN (convolutional layers)

- **Generator:** Dense 7×7×128 → reshape → Conv2DTranspose(64, stride 2, ReLU) → Conv2DTranspose(1, stride 2, tanh), with BatchNormalization.
- **Discriminator:** Conv2D(64, stride 2) → Conv2D(128, stride 2) with LeakyReLU(0.3) and Dropout(0.5) → Flatten → Dense(1, sigmoid).
- **Training:** same two-phase loop, 150 epochs, batch size 100.

**Result:** the generated images are far more varied and look like different clothing categories, showing that the convolutional architecture reduces mode collapse.

## How to run

1. Install the requirements:
   ```bash
   pip install numpy pandas matplotlib tensorflow keras
   ```
2. Download Fashion-MNIST in CSV format (for example from [Kaggle](https://www.kaggle.com/datasets/zalando-research/fashionmnist)) and update the path in the notebook:
   ```python
   train_data = pd.read_csv('/kaggle/input/fashionmnist/fashion-mnist_train.csv')
   ```
3. Open the notebook in Jupyter, Google Colab or Kaggle and run all cells. A GPU is recommended, especially for the 150-epoch DCGAN training.

## References

1. Goodfellow, I., et al. (2014). *Generative Adversarial Nets.* [arXiv:1406.2661](https://arxiv.org/abs/1406.2661)
2. Radford, A., Metz, L., & Chintala, S. (2015). *Unsupervised Representation Learning with Deep Convolutional GANs (DCGAN).* [arXiv:1511.06434](https://arxiv.org/abs/1511.06434)
3. Isola, P., et al. (2017). *Image-to-Image Translation with Conditional Adversarial Networks (Pix2Pix).* CVPR.
4. Zhu, J.-Y., et al. (2017). *Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks (CycleGAN).* ICCV.
5. Karras, T., Laine, S., & Aila, T. (2019). *A Style-Based Generator Architecture for GANs (StyleGAN).* CVPR.
