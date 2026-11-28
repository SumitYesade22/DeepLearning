# Adam (Adaptive Moment Estimation)

## 1. What is Adam?

Adam is an adaptive optimization algorithm that combines the ideas of Momentum and RMSprop.

It maintains two exponentially weighted moving averages:

1. **First Moment:** Moving average of gradients (Momentum concept).
2. **Second Moment:** Moving average of squared gradients (RMSprop concept).

By combining both, Adam adapts the update direction and effective step size for each parameter.

## 2. Why do we need Adam?

Different optimization algorithms address different problems.

### Momentum

- Uses past gradients to build velocity.
- Smooths updates by considering historical gradient directions.
- Helps accelerate movement in consistent directions.

### RMSprop

- Maintains a moving average of squared gradients.
- Adjusts the effective learning rate for each parameter.
- Prevents the learning rate from continuously shrinking like AdaGrad.

### Adam

Adam combines both ideas:

- Momentum provides information about gradient direction.
- RMSprop provides information about gradient magnitude.

This allows Adam to adapt both the direction and scale of parameter updates.

## 3. How Adam Works

Adam performs four main operations.

### Step 1: Calculate First Moment (Moving Average of Gradients)

`m_t = beta1 * m_(t-1) + (1-beta1) * g_t`

Where:

- `m_t` = first moment estimate.
- `beta1` = decay rate for the first moment.
- `g_t` = current gradient.
- `m_(t-1)` = previous first moment estimate.

**Connection with Momentum:**

This is the Exponentially Weighted Moving Average (EWMA) of gradients.

It maintains information about the recent gradient direction.

A commonly used value is:

`beta1 = 0.9`

### Step 2: Calculate Second Moment (Moving Average of Squared Gradients)

`v_t = beta2 * v_(t-1) + (1-beta2) * g_t^2`

Where:

- `v_t` = second moment estimate.
- `beta2` = decay rate for the second moment.
- `g_t^2` = squared current gradient.
- `v_(t-1)` = previous second moment estimate.

**Connection with RMSprop:**

This is the EWMA of squared gradients.

It tracks the recent magnitude of gradients and helps adapt the effective learning rate.

A commonly used value is:

`beta2 = 0.999`

### Step 3: Bias Correction

Adam initializes both moving averages to zero.

`m_0 = 0`

`v_0 = 0`

During the initial iterations, these moving averages are biased towards zero because they start with zero values.

To correct this initialization bias, Adam uses:

**First moment bias correction:**

`m_hat = m_t / (1-beta1^t)`

**Second moment bias correction:**

`v_hat = v_t / (1-beta2^t)`

Where:

- `m_hat` = bias-corrected first moment.
- `v_hat` = bias-corrected second moment.
- `t` = current optimization step.

As training progresses, the effect of initialization bias becomes smaller.

### Step 4: Update Weights

`w_t = w_(t-1) - learning_rate * (m_hat / (sqrt(v_hat) + epsilon))`

Where:

- `learning_rate` = base learning rate.
- `m_hat` = bias-corrected first moment.
- `v_hat` = bias-corrected second moment.
- `epsilon` = small constant for numerical stability.

The first moment provides the update direction, while the second moment scales the update according to recent gradient magnitudes.

The operation is performed element-wise for each parameter.

## 4. Understanding Bias Correction

Why is bias correction necessary?

Suppose:

- `beta1 = 0.9`
- `m_0 = 0`
- First gradient = 4

Calculate the first moment:

`m_1 = 0.9 * 0 + 0.1 * 4`

`m_1 = 0.4`

But the current gradient is 4, whereas the moving average is only 0.4.

This happens because the moving average started from zero.

Now apply bias correction:

`m_hat = 0.4 / (1 - 0.9^1)`

`m_hat = 0.4 / 0.1`

`m_hat = 4`

The bias-corrected estimate becomes 4.

Similarly, Adam corrects the second moment using:

`v_hat = v_t / (1-beta2^t)`

**Important:** Bias correction is particularly important during the initial optimization steps.

## 5. Numerical Example

Suppose:

- Initial weight = 10
- Learning rate = 0.1
- Gradient = 4
- `beta1 = 0.9`
- `beta2 = 0.999`
- Initial first moment = 0
- Initial second moment = 0
- `epsilon` is ignored for simplicity.

### Step 1: First Moment

`m_1 = 0.9 * 0 + 0.1 * 4`

`m_1 = 0.4`

### Step 2: Second Moment

`v_1 = 0.999 * 0 + 0.001 * 4^2`

`v_1 = 0.016`

### Step 3: Bias Correction

First moment:

`m_hat = 0.4 / (1 - 0.9)`

`m_hat = 4`

Second moment:

`v_hat = 0.016 / (1 - 0.999)`

`v_hat = 16`

### Step 4: Weight Update

`w_1 = 10 - 0.1 * (4 / sqrt(16))`

`w_1 = 10 - 0.1`

`w_1 = 9.9`

The updated weight is 9.9.

## 6. Understanding Beta1 and Beta2

| Hyperparameter | Purpose | Common Value |
|---|---|---|
| `beta1` | Controls decay of the first moment | 0.9 |
| `beta2` | Controls decay of the second moment | 0.999 |
| `learning_rate` | Controls the overall step size | 0.001 |
| `epsilon` | Numerical stability | 1e-7 (Keras default) |

### Beta1

- Controls how much historical gradient information is retained.
- Higher beta1 gives more importance to previous gradient estimates.
- Lower beta1 gives more importance to the current gradient.

### Beta2

- Controls how much historical squared-gradient information is retained.
- Higher beta2 gives a smoother estimate of squared gradients.
- Lower beta2 makes the estimate respond more quickly to recent changes.

## 7. Advantages of Adam

1. **Adaptive learning rate:** Maintains individual effective learning rates for parameters.
2. **Momentum:** Uses historical gradient information to smooth update directions.
3. **RMSprop-like scaling:** Uses squared-gradient history to adjust update magnitudes.
4. **Bias correction:** Corrects the initial bias caused by zero initialization of moment estimates.
5. **Computational efficiency:** Requires only two additional moving-average states per parameter.
6. **Practical performance:** Often works well as a default optimizer for deep learning tasks.

## 8. Limitations of Adam

1. Requires tuning hyperparameters such as learning rate, beta1 and beta2.
2. Does not guarantee finding the global minimum.
3. Can sometimes generalize worse than SGD with Momentum on certain tasks.
4. Adaptive learning rates do not guarantee convergence for every optimization problem.
5. Maintains additional memory for first and second moment estimates.

## 9. Adam vs Other Optimizers

| Aspect | Momentum | AdaGrad | RMSprop | Adam |
|---|---|---|---|---|
| Gradient average | Yes | No | No | Yes |
| Squared-gradient average | No | Cumulative sum | Yes | Yes |
| Adaptive per-parameter LR | No | Yes | Yes | Yes |
| Bias correction | No | No | No | Yes |
| Main idea | Smooth update direction | Accumulate squared gradients | Moving average of squared gradients | Combines first and second moments |

## 10. Implementation in Keras

```python
from tensorflow.keras.optimizers import Adam

optimizer = Adam(
    learning_rate=0.001,
    beta_1=0.9,
    beta_2=0.999,
    epsilon=1e-7
)
```

- `learning_rate`: Base learning rate.
- `beta_1`: Decay rate for first moment.
- `beta_2`: Decay rate for second moment.
- `epsilon`: Small constant for numerical stability.

## 11. Key Takeaways

- Adam stands for Adaptive Moment Estimation.
- It combines the ideas of Momentum and RMSprop.
- First Moment is the EWMA of gradients.
- Second Moment is the EWMA of squared gradients.
- Bias correction compensates for zero initialization of moment estimates.
- First moment helps determine update direction.
- Second moment helps adapt the effective learning rate.
- Adam is widely used in deep learning because it combines momentum-based updates with adaptive learning rates.