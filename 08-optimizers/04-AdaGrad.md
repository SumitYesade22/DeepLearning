# AdaGrad (Adaptive Gradient Algorithm)

## 1. What is AdaGrad?

AdaGrad is an adaptive optimization algorithm that automatically adjusts the learning rate for each model parameter based on its historical gradients.

Unlike standard Gradient Descent, which generally uses the same learning rate for all parameters, AdaGrad maintains a separate effective learning rate for every parameter.

**Main idea:**
- Frequently updated parameters receive progressively smaller learning rates.
- Infrequently updated parameters retain comparatively larger learning rates.

## 2. Why do we need AdaGrad?

In real-world datasets, different features can have different frequencies and gradient magnitudes.

For example, in text classification:

- Common words such as `offer` may appear in many documents.
- Rare words such as `inheritance` may appear in very few documents.

This creates sparse, high-dimensional feature representations.

When a feature is inactive (zero), its corresponding parameter often receives a zero gradient for that training example.

Consequently:
- Frequently active features accumulate squared gradients quickly.
- Rarely active features accumulate squared gradients slowly.

AdaGrad adjusts learning rates according to this historical gradient activity.

This helps rare features receive relatively larger updates when they become active.

**Important:** A small current gradient does not automatically mean a parameter needs a larger update. AdaGrad considers the historical squared gradients along with the current gradient.

## 3. How AdaGrad Works

AdaGrad performs three main operations.

### Step 1: Accumulate squared gradients

`G_t = G_(t-1) + g_t^2`

Where:

- `G_t` = accumulated squared gradients up to the current step.
- `G_(t-1)` = previous accumulated squared gradients.
- `g_t` = current gradient.

**Why square the gradients?**

1. Prevents positive and negative gradients from cancelling each other.
2. Gives larger gradients a greater contribution.
3. Ensures the accumulated value remains non-negative.

Each parameter maintains its own accumulator.

### Step 2: Calculate the effective learning rate

`effective_lr = learning_rate / (sqrt(G_t) + epsilon)`

Where:

- `learning_rate` = initial learning rate.
- `G_t` = accumulated squared gradients.
- `epsilon` = small constant (e.g. `1e-8`) to prevent division by zero.

As accumulated squared gradients increase, the effective learning rate decreases.

### Step 3: Update the weights

`w_t = w_(t-1) - effective_lr * g_t`

Substituting the effective learning rate:

`w_t = w_(t-1) - (learning_rate / (sqrt(G_t) + epsilon)) * g_t`

The operations are performed element-wise for each parameter.

## 4. Numerical Example

Suppose:

- Initial weight = 10
- Learning rate = 0.1
- Initial accumulator = 0
- Gradient at each step = 4
- Ignore epsilon for simplicity.

### Iteration 1

`G_1 = 0 + 4^2 = 16`

`effective_lr = 0.1 / sqrt(16) = 0.025`

`w_1 = 10 - (0.025 * 4)`

`w_1 = 9.9`

### Iteration 2

`G_2 = 16 + 4^2 = 32`

`effective_lr = 0.1 / sqrt(32) = 0.01768`

`w_2 = 9.9 - (0.01768 * 4)`

`w_2 = 9.8293`

### Iteration 3

`G_3 = 32 + 4^2 = 48`

`effective_lr = 0.1 / sqrt(48) = 0.01443`

`w_3 = 9.8293 - (0.01443 * 4)`

`w_3 ≈ 9.7716`

**Observation:** The effective learning rate decreases as squared gradients accumulate.

## 5. Why is AdaGrad Useful for Sparse Data?

Sparse datasets contain many zero-valued feature entries.

Example: Text classification using Bag of Words or TF-IDF.

Consider two features:

- `offer`: appears frequently.
- `inheritance`: appears rarely.

When a feature is inactive, its corresponding parameter often receives a zero gradient.

Therefore:

- Frequently active feature → squared gradients accumulate quickly → effective learning rate decreases.
- Rarely active feature → squared gradients accumulate slowly → effective learning rate remains comparatively larger.

This helps infrequent features receive meaningful parameter updates when they are active.

**Important:** Feature frequency alone does not determine the gradient magnitude. The actual gradient also depends on the loss and model prediction.

## 6. Advantages of AdaGrad

1. **Adaptive learning rate:** Automatically adjusts the learning rate for each parameter.
2. **Sparse data:** Particularly useful for sparse, high-dimensional datasets.
3. **No manual per-parameter tuning:** Maintains individual learning-rate adjustments.
4. **Large gradient control:** Reduces effective learning rates for parameters with large accumulated squared gradients.

## 7. Limitations of AdaGrad

### Continuously Decreasing Learning Rate

The main limitation of AdaGrad is that it continuously accumulates squared gradients.

`G_t = G_(t-1) + g_t^2`

Since squared gradients are non-negative, the accumulator never decreases.

Consequently:

1. Accumulated squared gradients keep increasing.
2. The denominator becomes larger.
3. Effective learning rate keeps decreasing.
4. Eventually, updates can become extremely small.
5. Training may slow down or stop making meaningful progress.

This makes AdaGrad less suitable for some long-running deep learning tasks.

## 8. AdaGrad vs Momentum

| Aspect | Momentum | AdaGrad |
|---|---|---|
| Main idea | Uses past gradients to build velocity | Accumulates past squared gradients |
| Learning rate | Generally fixed | Adaptive per parameter |
| History maintained | Velocity | Squared-gradient accumulator |
| Main benefit | Accelerates consistent movement | Adapts learning rates individually |
| Limitation | Can oscillate or overshoot | Learning rate can become too small |

## 9. Implementation (Keras)

```python
from tensorflow.keras.optimizers import Adagrad

optimizer = Adagrad(
    learning_rate=0.01,
    epsilon=1e-7
)
```

- `learning_rate`: Initial learning rate.
- `epsilon`: Small constant for numerical stability.

## 10. Key Takeaways

- AdaGrad stands for Adaptive Gradient Algorithm.
- It maintains a separate squared-gradient accumulator for each parameter.
- Frequently updated parameters get progressively smaller effective learning rates.
- Infrequently updated parameters can retain comparatively larger effective learning rates.
- It is particularly useful for sparse, high-dimensional data.
- Its biggest limitation is the continuously decreasing learning rate.
