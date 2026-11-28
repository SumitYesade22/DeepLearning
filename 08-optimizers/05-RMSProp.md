# RMSprop (Root Mean Square Propagation)

## 1. What is RMSprop?

RMSprop is an adaptive optimization algorithm that adjusts the learning rate individually for each model parameter.

It improves upon AdaGrad by using an Exponentially Weighted Moving Average (EWMA) of squared gradients instead of accumulating all past squared gradients.

**Main idea:**

- Maintain a moving average of squared gradients.
- Give more importance to recent gradients.
- Gradually reduce the influence of older gradients.
- Adapt the effective learning rate for each parameter.

## 2. Why do we need RMSprop?

AdaGrad has a major limitation.

It continuously accumulates squared gradients:

`G_t = G_(t-1) + g_t^2`

Since squared gradients are always non-negative, the accumulator never decreases.

Consequently:

1. Accumulated squared gradients keep increasing.
2. The denominator becomes larger.
3. Effective learning rate keeps decreasing.
4. Eventually, weight updates can become extremely small.

**RMSprop solves this problem by using a moving average instead of an ever-growing cumulative sum.**

It allows older gradients to gradually lose their influence.

## 3. How RMSprop Works

RMSprop performs three main operations.

### Step 1: Calculate the moving average of squared gradients

`s_t = rho * s_(t-1) + (1-rho) * g_t^2`

Where:

- `s_t` = moving average of squared gradients.
- `s_(t-1)` = previous moving average.
- `g_t` = current gradient.
- `rho` = decay rate (commonly 0.9).

**Why use (1-rho)?**

The formula combines:

- `rho * previous_average`: Retains historical information.
- `(1-rho) * current_squared_gradient`: Adds the contribution of the current gradient.

For example, if `rho = 0.9`:

- 90% weight is given to the previous moving average.
- 10% weight is given to the current squared gradient.

Older gradients gradually lose influence as new gradients arrive.

### Step 2: Calculate the effective learning rate

`effective_lr = learning_rate / (sqrt(s_t) + epsilon)`

Where:

- `learning_rate` = initial learning rate.
- `s_t` = moving average of squared gradients.
- `epsilon` = small constant for numerical stability.

If recent squared gradients are large, the denominator increases and the effective learning rate decreases.

If recent squared gradients are small, the effective learning rate can remain comparatively larger.

### Step 3: Update the weights

`w_t = w_(t-1) - effective_lr * g_t`

Substituting the effective learning rate:

`w_t = w_(t-1) - (learning_rate / (sqrt(s_t) + epsilon)) * g_t`

The operations are performed element-wise for each parameter.

## 4. Numerical Example

Suppose:

- Initial weight = 10
- Learning rate = 0.1
- Rho = 0.9
- Initial moving average = 0
- Epsilon is ignored for simplicity.
- Gradient at each step = 4

### Iteration 1

Calculate moving average:

`s_1 = 0.9 * 0 + 0.1 * 4^2`

`s_1 = 1.6`

Calculate effective learning rate:

`effective_lr = 0.1 / sqrt(1.6)`

`effective_lr ≈ 0.07906`

Update weight:

`w_1 = 10 - (0.07906 * 4)`

`w_1 ≈ 9.6838`

### Iteration 2

Calculate moving average:

`s_2 = 0.9 * 1.6 + 0.1 * 4^2`

`s_2 = 3.04`

Calculate effective learning rate:

`effective_lr = 0.1 / sqrt(3.04)`

`effective_lr ≈ 0.05735`

Update weight:

`w_2 = 9.6838 - (0.05735 * 4)`

`w_2 ≈ 9.4544`

### Iteration 3

Calculate moving average:

`s_3 = 0.9 * 3.04 + 0.1 * 4^2`

`s_3 = 4.336`

Calculate effective learning rate:

`effective_lr = 0.1 / sqrt(4.336)`

`effective_lr ≈ 0.04802`

Update weight:

`w_3 = 9.4544 - (0.04802 * 4)`

`w_3 ≈ 9.2623`

**Observation:** The moving average increases as recent squared gradients accumulate, reducing the effective learning rate.

Unlike AdaGrad, older squared gradients gradually lose their influence.

## 5. Understanding Rho (Decay Rate)

` s_t = rho * s_(t-1) + (1-rho) * g_t^2`

Rho controls how much importance is given to historical squared gradients.

| Rho | Effect |
|---|---|
| Close to 1 | More historical influence; slower adaptation |
| Close to 0 | More importance to recent gradients; faster adaptation |

For example:

- `rho = 0.9`: 90% previous average and 10% current squared gradient.
- `rho = 0.99`: 99% previous average and 1% current squared gradient.

A commonly used value is `0.9`.

## 6. AdaGrad vs RMSprop

| Aspect | AdaGrad | RMSprop |
|---|---|---|
| Gradient history | Cumulative squared gradients | Moving average of squared gradients |
| Formula | `G_t = G_(t-1) + g_t^2` | `s_t = rho*s_(t-1) + (1-rho)*g_t^2` |
| Older gradients | Never removed | Gradually lose influence |
| Effective learning rate | Continuously tends to decrease | Adapts according to recent gradient history |
| Main limitation | Learning rate may become extremely small | Requires choosing a suitable decay rate |

## 7. Advantages of RMSprop

1. **Adaptive learning rate:** Maintains an individual effective learning rate for each parameter.
2. **Addresses AdaGrad's limitation:** Does not continuously accumulate all past squared gradients.
3. **Recent gradient information:** Gives more importance to recent gradients.
4. **Suitable for non-stationary objectives:** Can adapt when gradient magnitudes change during training.
5. **Helps optimization:** Can improve training stability when parameters have different gradient scales.

## 8. Limitations of RMSprop

1. Requires tuning the learning rate and decay rate.
2. Does not guarantee finding the global minimum.
3. Can still converge poorly with unsuitable hyperparameters.
4. Does not directly use the first moment (average gradient) as Momentum does.

## 9. Implementation in Keras

```python
from tensorflow.keras.optimizers import RMSprop

optimizer = RMSprop(
    learning_rate=0.001,
    rho=0.9,
    epsilon=1e-7
)
```

- `learning_rate`: Initial learning rate.
- `rho`: Decay rate for the moving average of squared gradients.
- `epsilon`: Small constant for numerical stability.

## 10. Key Takeaways

- RMSprop stands for Root Mean Square Propagation.
- It was designed to address AdaGrad's continuously decreasing learning rate.
- It uses EWMA of squared gradients.
- Recent gradients receive more importance than older gradients.
- Each parameter has its own adaptive effective learning rate.
- Unlike AdaGrad, it does not accumulate all historical squared gradients indefinitely.

**Next Topic: Adam (Adaptive Moment Estimation)**

Adam combines two important ideas:

1. Momentum: Uses an exponential moving average of gradients (first moment).
2. RMSprop: Uses an exponential moving average of squared gradients (second moment).

This allows Adam to adapt both the update direction and the effective learning rate.