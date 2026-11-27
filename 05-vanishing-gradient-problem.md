# Vanishing Gradient Problem

## 1. What is Vanishing Gradient?

Vanishing Gradient is a problem in deep neural networks where gradients become extremely small as they are propagated backwards from the output layer towards earlier layers.

As a result, weights in the earlier layers receive very small updates and learn extremely slowly or may stop learning effectively.

**Why does it happen?**

Backpropagation uses the chain rule. During gradient calculation, derivatives from multiple layers are multiplied together.

When these derivatives are repeatedly smaller than 1, their product can become extremely close to zero.

## 2. Mathematical Intuition

Consider a neural network with multiple layers.

Using the chain rule:

`dL/dw1 = (dL/da4) * (da4/dz4) * (dz4/da3) * (da3/dz3) * ... * (dz1/dw1)`

Suppose several activation derivatives are approximately `0.1`.

After multiplying multiple such derivatives:

`0.1 * 0.1 * 0.1 * 0.1 = 0.0001`

As the number of layers increases, the gradient can become extremely small.

Consequently, earlier layers receive almost no meaningful weight updates.

## 3. Why Do Sigmoid and Tanh Cause Vanishing Gradients?

### Sigmoid

`sigmoid(z) = 1 / (1 + e^(-z))`

Derivative:

`sigmoid'(z) = sigmoid(z) * (1 - sigmoid(z))`

The maximum derivative of sigmoid is `0.25`.

When the input is very positive or very negative, sigmoid enters its saturation regions.

In these regions, its derivative approaches zero.

Therefore, during backpropagation, multiplying several small derivatives can cause gradients to vanish.

### Tanh

`tanh'(z) = 1 - tanh(z)^2`

Its derivative also approaches zero when the input is very large or very negative.

Therefore, tanh can also contribute to vanishing gradients.

## 4. Effects of Vanishing Gradients

- Earlier layers learn very slowly.
- Weight updates become extremely small.
- Training may become slow or get stuck.
- Deep networks may struggle to learn useful representations in earlier layers.

## 5. Techniques to Reduce Vanishing Gradients

### 1. ReLU Activation

`ReLU(z) = max(0, z)`

For positive inputs, its derivative is 1.

This helps avoid repeatedly multiplying by small derivatives in the positive activation region.

**Limitation:** ReLU can suffer from the Dead ReLU problem when neurons remain in the negative region and produce zero gradients.

### 2. Proper Weight Initialization

- Xavier/Glorot initialization: Commonly used with sigmoid and tanh.
- He initialization: Commonly used with ReLU and its variants.

Proper initialization helps maintain reasonable signal and gradient magnitudes across layers.

### 3. Batch Normalization

Batch Normalization normalizes layer activations during training.

It can improve optimization stability and help reduce saturation in some networks.

### 4. Residual Connections

Residual connections provide shortcut paths that allow information and gradients to flow across multiple layers.

They are commonly used in deep architectures such as ResNet.

### 5. LSTM and GRU

LSTM and GRU use gating mechanisms to help preserve information and gradients over longer sequences.

They are useful for sequential data and help address long-term dependency problems in traditional RNNs.

## 6. Vanishing Gradient vs Exploding Gradient

| Vanishing Gradient | Exploding Gradient |
|---|---|
| Gradients become extremely small. | Gradients become extremely large. |
| Weight updates become tiny. | Weight updates become excessively large. |
| Learning becomes very slow. | Training can become unstable. |
| ReLU, proper initialization, residual connections can help. | Gradient clipping and proper initialization can help. |

