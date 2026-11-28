# Momentum Optimizer

## 1. What is Momentum?

Momentum is an optimization technique that improves Gradient Descent by incorporating information from previous gradients into the current parameter update.

Instead of relying only on the current gradient, Momentum maintains a running velocity that accumulates information from past gradients.

It is inspired by the concept of momentum in physics, where an object maintains its motion due to its previous velocity.

## 2. Why Do We Need Momentum?

Normal Gradient Descent updates parameters using:

`w_new = w_old - learning_rate * gradient`

However, it can face some optimization problems:

### A. Oscillations

- In narrow valleys, gradients can be very large in one direction and small in another.
- Gradient Descent may repeatedly move from one side of the valley to the other.
- This creates zigzag movements and slows convergence.

### B. Slow Convergence

- In shallow regions, gradients can be small.
- Parameter updates become small.
- Reaching the minimum can take many iterations.

### C. Noisy Gradients

- In SGD and mini-batch SGD, gradients are calculated using individual samples or mini-batches.
- Different batches can produce gradients pointing in different directions.
- This can cause noisy and unstable parameter updates.

**Momentum helps address these problems by using information from previous gradients.**

## 3. How Does Momentum Work?

Momentum maintains a velocity term that accumulates information from previous gradients.

### Step 1: Calculate Velocity

`v_t = β * v_(t-1) +  α  * g_t`

Where:

- `v_t` = Current velocity (exponentially weighted gradient average).
- `v_(t-1)` = Previous velocity.
- `g_t` = Current gradient.
- `β` = Momentum coefficient, generally close to 1.

### Step 2: Update Parameters

`w_t = w_(t-1) - v_t`

Where:

- `w_t` = Updated parameter.
- `α` = Learning rate.
- `v_t` = Current velocity.

### Role of Beta (β)

- Higher beta: More influence from previous gradients; smoother updates.
- Lower beta: More influence from the current gradient; less memory of previous gradients.

A commonly used value is `β = 0.9`.

## 4. How Does Momentum Reduce Oscillations?

Consider a narrow valley in the loss landscape.

- In the steep direction, gradients repeatedly change direction.
- Their accumulated influence can partially cancel out.
- In the shallow direction, gradients tend to point in a consistent direction.
- Their influence accumulates over iterations.

As a result:

- Oscillations in steep directions are reduced.
- Progress in consistent directions becomes faster.
- Convergence can become more efficient.

## 5. Advantages of Momentum

1. Reduces oscillations during optimization.
2. Accelerates progress in directions with consistent gradients.
3. Smooths noisy gradient updates.
4. Can improve convergence speed compared with ordinary SGD.
5. Helps maintain movement through regions where gradients become temporarily small.

## 6. Disadvantages of Momentum

1. **Additional Hyperparameter:** Requires tuning the momentum coefficient (`β`).
2. **Learning Rate Still Matters:** A very high learning rate can still cause overshooting or divergence.
3. **Overshooting:** Accumulated velocity can carry parameters past the minimum.
4. **Not a Global Minimum Guarantee:** Momentum does not guarantee finding the global minimum.
5. **Not a Complete Solution:** It does not directly solve vanishing gradients or guarantee escape from every saddle point or plateau.
6. **Additional State:** Stores a velocity value for each trainable parameter, increasing memory usage.

## 7. Momentum vs Normal Gradient Descent

| Gradient Descent | Momentum |
|---|---|
| Uses current gradient | Uses current and previous gradient information |
| Can oscillate in narrow valleys | Can reduce oscillations |
| May progress slowly in consistent directions | Can accelerate progress in consistent directions |
| No velocity term | Maintains a velocity term |
| Fewer hyperparameters | Requires momentum coefficient |

## 8. Implementation in Keras

```python
from tensorflow.keras.optimizers import SGD

optimizer = SGD(
    learning_rate=0.01,
    momentum=0.9
)
```

Here, `momentum=0.9` controls how much previous gradient information contributes to the velocity.

## 9. Important Note: Momentum Formula Variants

Two commonly used formulations are:

**EMA-style Momentum:**

`v_t = β * v_(t-1) + (1-β) * g_t`

`w_t = w_(t-1) - α * v_t`

**Classical Momentum:**

`v_t = β * v_(t-1) + g_t`

`w_t = w_(t-1) - α * v_t`

Both accumulate previous gradient information, but their velocity scales differ. The numerical example in these notes uses the EMA-style formulation.