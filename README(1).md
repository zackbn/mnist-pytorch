# MNIST digit classifier with PyTorch

A simple fully connected neural network that recognises handwritten digits (0 to 9), written from scratch in PyTorch to learn the basics of deep learning.

## Model

| Layer | Input | Output |
|---|---|---|
| Flatten | 1 × 28 × 28 | 784 |
| Linear + ReLU | 784 | 50 |
| Linear | 50 | 10 |

The network has 39,760 trainable parameters. It is trained with cross-entropy loss and the Adam optimizer (learning rate 0.001).

## Results

Obtained with 50 epochs and a batch size of 60:

| Dataset | Correct | Accuracy |
|---|---|---|
| Train | 59,996 / 60,000 | 99.99 % |
| Test | 9,720 / 10,000 | 97.20 % |

The gap between train and test accuracy shows some overfitting. The notebook now uses 20 epochs and a batch size of 64, so your numbers may differ slightly.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook mnist_pytorch.ipynb
```

The MNIST dataset is downloaded automatically into `dataset/` on the first run. A GPU is used if one is available.

## Next steps

- Add dropout to reduce overfitting
- Plot a confusion matrix
- Replace the network with a CNN
