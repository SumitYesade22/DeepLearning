
# Weight Initialization Techniques

## 1. What is Weight Initialization?

Weight initialization is the process of assigning initial values to the weights of a neural network before training begins.

Each neuron calculates:

`z = w1*x1 + w2*x2 + ... + wn*xn + b`

The initial scale of weights affects:

- Forward propagation: Activation values passing through layers.
- Backpropagation: Gradients flowing backwards through layers.

### Why is Weight Initialization Important?

Poor weight initialization can cause:

- **Exploding activations:** Values become excessively large across layers.
- **Vanishing activations:** Values become excessively small across layers.
- **Exploding gradients:** Gradients become excessively large during backpropagation.
- **Vanishing gradients:** Gradients become excessively small during backpropagation.

Proper initialization helps maintain a suitable signal scale during training.

---

## 2. Xavier / Glorot Initialization

Xavier Initialization, also known as Glorot Initialization, was designed to maintain approximately stable variance during both forward and backward propagation.

It considers both incoming and outgoing connections.

### Key Terms

- `fan_in`: Number of incoming connections to a layer's neuron.
- `fan_out`: Number of outgoing connections from a layer's neuron.

### Intuition

Var(Z) ≈ fan_in × Var(W) × Var(X)

During forward propagation, the approximate variance-preserving condition is:

`Var(W) = 1 / fan_in`

During backward propagation, the approximate variance-preserving condition is:

`Var(W) = 1 / fan_out`

Xavier balances both conditions to obtain:

### Xavier Normal

`Var(W) = 2 / (fan_in + fan_out)`

`Std(W) = sqrt(2 / (fan_in + fan_out))`

Weights are sampled from a normal distribution with mean 0 and the calculated variance.

### Xavier Uniform

`W ~ Uniform(-a, +a)`

`a = sqrt(6 / (fan_in + fan_out))`

### Example

Suppose:

- `fan_in = 4`
- `fan_out = 6`

Then:

`Var(W) = 2 / (4 + 6) = 0.2`

`Std(W) = sqrt(0.2) ≈ 0.447`

### Commonly Used With

- Tanh activation
- Sigmoid activation

Xavier is particularly suitable for activations such as Tanh, where maintaining signal variance is important.

---

## 3. He / Kaiming Initialization

He Initialization, also known as Kaiming Initialization, was designed primarily for ReLU-based networks.

### Why Was He Initialization Introduced?

ReLU activation:

`f(x) = max(0, x)`

ReLU converts all negative inputs into zero while keeping positive inputs unchanged.

Assuming approximately symmetric pre-activation values, roughly half the activations become zero.

This reduces the activation's second moment.

He Initialization accounts for this effect by using a larger weight variance than Xavier in typical ReLU networks.

### He Normal

`Var(W) = 2 / fan_in`

`Std(W) = sqrt(2 / fan_in)`

Weights are sampled from a normal distribution with mean 0 and the calculated variance.

### He Uniform

`W ~ Uniform(-a, +a)`

`a = sqrt(6 / fan_in)`

### Intuition Behind the Formula

Approximately:

`Var(Activation) ≈ (1/2) * fan_in * Var(W)`

To maintain the activation's second moment approximately:

`1 ≈ (1/2) * fan_in * Var(W)`

Therefore:

`Var(W) = 2 / fan_in`

### Commonly Used With

- ReLU
- Leaky ReLU (with an appropriate He variant)

---

## 4. Xavier vs He Initialization

| Property | Xavier / Glorot | He / Kaiming |
|---|---|---|
| Main purpose | Balance forward and backward variance | Account for ReLU's zeroing effect |
| Normal variance | `2/(fan_in + fan_out)` | `2/fan_in` |
| Uniform range | `±sqrt(6/(fan_in + fan_out))` | `±sqrt(6/fan_in)` |
| Considers | fan_in and fan_out | Primarily fan_in |
| Common activation | Tanh, Sigmoid | ReLU, Leaky ReLU |

---

## 5. Important Points

1. Weight initialization happens before training begins.
2. Backpropagation does not initialize weights again; it calculates gradients and updates existing weights.
3. The same initial weights participate in both forward and backward propagation.
4. Xavier considers backward gradient flow while selecting initial weights, even though initialization happens before backpropagation.
5. Xavier and He do not guarantee that every layer's output variance will remain exactly 1.
6. Their formulas rely on simplifying assumptions about input distributions, independence and activation behaviour.
7. Initialization controls the starting scale of weights; it does not permanently constrain their values during training.

### Other Initialization Techniques

| Technique | Common use |
|---|---|
| LeCun Normal | SELU |
| Xavier / Glorot | Tanh, Sigmoid |
| He / Kaiming | ReLU, Leaky ReLU |

**Key Takeaway:**

- Xavier balances the approximate variance requirements of forward and backward propagation.
- He accounts for ReLU's effect on activation values.
- Both aim to provide a suitable starting point for neural network training.

# Batch Normalization

## 1. What is Batch Normalization?

Batch Normalization (BN) is a technique used in Neural Networks to normalize the activations of a layer using the mean and variance of the current mini-batch.

It was introduced to make neural network training more stable and efficient.

It performs two main operations:
1. Normalizes the activations.
2. Applies learnable scaling and shifting parameters.

## 2. Why Do We Need Batch Normalization?

During neural network training, weights are continuously updated through backpropagation.

Consider two consecutive layers:

- Layer 1 produces outputs that become inputs to Layer 2.
- As Layer 1's weights change, its output distribution can also change.
- Consequently, Layer 2 receives inputs with changing scales and distributions.

This can make optimization harder, especially when activations such as Sigmoid or Tanh enter their saturation regions.

Batch Normalization helps by keeping the scale of layer activations more controlled during training.

**Benefits:**
- Makes training more stable.
- Often allows higher learning rates.
- Can improve convergence speed.
- May provide a regularization effect due to mini-batch statistics.

Note: Batch Normalization is not a replacement for input feature scaling. It normalizes intermediate layer activations.

## 3. How Does Batch Normalization Work?

Consider the outputs of one neuron for a mini-batch of four samples:

`X = [2, 4, 6, 8]`

### Step 1: Calculate Mini-Batch Mean

`μ = (2 + 4 + 6 + 8) / 4 = 5`

### Step 2: Calculate Mini-Batch Variance

`σ² = [(2-5)² + (4-5)² + (6-5)² + (8-5)²] / 4`

`σ² = 5`

### Step 3: Normalize the Activations

`X_normalized = (X - μ) / sqrt(σ² + ε)`

Where:
- `μ` = mini-batch mean
- `σ²` = mini-batch variance
- `ε` = small constant to avoid division by zero

After normalization, the activations have approximately zero mean and unit variance.

### Step 4: Apply Scaling and Shifting

`Y = γ * X_normalized + β`

Where:
- `γ (gamma)` = learnable scaling parameter.
- `β (beta)` = learnable shifting parameter.

**Why are gamma and beta required?**

Normalization may restrict the distribution of activations. The network should be able to learn the scale and position that work best for the task.

Therefore, gamma and beta allow the network to adjust normalized activations.

Both are trainable parameters and are updated through backpropagation.

## 4. Complete Batch Normalization Formula

`Y = γ * ((X - μ) / sqrt(σ² + ε)) + β`

This formula is simply:

1. Standardization (subtract mean and divide by standard deviation).
2. Learnable scaling and shifting.

## 5. Training vs Inference

Batch Normalization behaves differently during training and inference.

### During Training

- Calculates mean and variance using the current mini-batch.
- Normalizes activations using these statistics.
- Updates moving mean and moving variance estimates.
- Gamma and beta are learned through backpropagation.

### During Inference

- Does not calculate mean and variance from the incoming test batch.
- Uses the moving mean and moving variance collected during training.
- Gamma and beta remain at their learned values.

Inference formula:

`Y = γ * ((X - moving_mean) / sqrt(moving_variance + ε)) + β`

### Moving Mean and Moving Variance

These are running estimates of the batch statistics.

For example:

`moving_mean = momentum * old_moving_mean + (1 - momentum) * batch_mean`

`moving_variance = momentum * old_moving_variance + (1 - momentum) * batch_variance`

They are updated during training but are not trainable parameters like gamma and beta.

## 6. Important Points and Limitations

- Batch Normalization is generally applied between a Dense/Convolutional layer and its activation function.
- It is commonly used with mini-batch training.
- Standard BatchNorm can become problematic with batch size 1 because the batch variance becomes zero.
- Very small batches can produce noisy estimates of mean and variance.
- BatchNorm is commonly used in CNNs and other neural network architectures.
- Layer Normalization is an alternative that normalizes across features within each sample rather than across samples in a batch.

**Important distinction:**

| Concept | Purpose |
|---|---|
| Feature Scaling | Scales input features before model training |
| Batch Normalization | Normalizes intermediate layer activations |
| Layer Normalization | Normalizes features within an individual sample |

## 7. Implementation Using Keras

```python
from tensorflow.keras.layers import BatchNormalization

BatchNormalization()
```

Example inside a model:

```python
Dense(128),
BatchNormalization(),
ReLU()
```

`BatchNormalization()` adds a Batch Normalization layer to the neural network.




activation func
weight initialization 
batch normalization
gradient clipping