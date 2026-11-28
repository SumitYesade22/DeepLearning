# Nesterov Accelerated Gradient (NAG)

## 1. What is NAG?

Nesterov Accelerated Gradient (NAG) is an optimization algorithm that improves upon classical Momentum.

Both algorithms use past gradients to build velocity and accelerate movement in a consistent direction.

The key difference:

- **Momentum:** Calculates the gradient at the current position.
- **NAG:** Calculates the gradient at an estimated future position (lookahead position).

NAG uses this lookahead gradient to make a more informed update.

## 2. Why do we need NAG?

In classical Momentum, the optimizer uses accumulated velocity to move toward the minimum.

However, velocity may become large, and the optimizer can overshoot the minimum.

NAG addresses this by first estimating where the optimizer will move due to its existing momentum and then calculating the gradient at that estimated position.

This helps it correct its direction earlier.

## 3. Working of NAG

NAG works in the following steps.

**Step 1: Calculate the lookahead position**

Temporarily estimate the future position using previous velocity.

`w_lookahead = w_(t-1) - beta * v_(t-1)`

**Step 2: Calculate gradient at the lookahead position**

`g_t = gradient(L(w_lookahead))`

Notice that the gradient is calculated at the lookahead position, not at the current weight.

**Step 3: Update velocity**

`v_t = beta * v_(t-1) + learning_rate * g_t`

**Step 4: Update the actual weight**

`w_t = w_(t-1) - v_t`

The lookahead position is temporary. The actual weight is updated only in Step 4.

## 4. Numerical Example

Suppose:

- Current weight = 10
- Previous velocity = 2
- Momentum coefficient (beta) = 0.9
- Learning rate = 0.1

Assume the gradient function is:

`gradient(L(w)) = 2 * (w - 5)`

### Step 1: Calculate lookahead position

`w_lookahead = 10 - (0.9 * 2)`

`w_lookahead = 8.2`

### Step 2: Calculate gradient at lookahead position

`g_t = 2 * (8.2 - 5)`

`g_t = 6.4`

### Step 3: Update velocity

`v_t = (0.9 * 2) + (0.1 * 6.4)`

`v_t = 1.8 + 0.64`

`v_t = 2.44`

### Step 4: Update actual weight

`w_t = 10 - 2.44`

`w_t = 7.56`

The updated weight is 7.56.

**Important:** NAG calculated the gradient at 8.2 (lookahead position), but updated the actual weight from 10 to 7.56.

## 5. Momentum vs NAG

| Aspect | Momentum | NAG |
|---|---|---|
| Gradient calculation | Current position | Lookahead position |
| Previous velocity | Used | Used |
| Lookahead step | No | Yes |
| Direction correction | Based on current gradient | Based on lookahead gradient |
| Main benefit | Accelerates consistent movement | More informed correction of movement |

### Momentum formula

`v_t = beta * v_(t-1) + learning_rate * gradient(L(w_(t-1)))`

`w_t = w_(t-1) - v_t`

### NAG formula

`w_lookahead = w_(t-1) - beta * v_(t-1)`

`v_t = beta * v_(t-1) + learning_rate * gradient(L(w_lookahead))`

`w_t = w_(t-1) - v_t`

## 6. Advantages of NAG

1. **Lookahead correction:** Calculates the gradient after considering the momentum direction.
2. **Reduced overshooting:** Can correct movement earlier when the lookahead gradient indicates that the optimizer is approaching a minimum.
3. **Faster convergence:** Can improve optimization speed compared with ordinary Momentum on some problems.
4. **Better direction estimation:** Uses information from the estimated future position rather than relying only on the current position.

These benefits are not guaranteed for every loss landscape or learning-rate setting.

## 7. Limitations of NAG

1. Still requires choosing a suitable learning rate.
2. Can oscillate or diverge if the learning rate is too high.
3. Requires additional computation to evaluate the gradient at the lookahead position.
4. Does not guarantee finding the global minimum.

## 8. NAG in Keras

Keras supports Nesterov Momentum through the `nesterov=True` argument in SGD.

```python
from tensorflow.keras.optimizers import SGD

optimizer = SGD(
    learning_rate=0.01,
    momentum=0.9,
    nesterov=True
)
```

- `learning_rate`: Controls the step size.
- `momentum`: Controls the influence of previous velocity.
- `nesterov=True`: Enables Nesterov Accelerated Gradient.

With `nesterov=False`, SGD uses ordinary Momentum when momentum is nonzero.

With `nesterov=True`, it uses the Nesterov variant.

## 9. Key Takeaway

The fundamental difference between Momentum and NAG is where the gradient is calculated.

- Momentum: Calculates the gradient at the current position and then updates the weight using velocity.
- NAG: Estimates the lookahead position using previous velocity, calculates the gradient there, and then updates the actual weight.

**Remember:** Momentum looks at the current position; NAG looks ahead in the direction it is already moving.