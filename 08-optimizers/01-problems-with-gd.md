# Problems with Gradient Descent

## 1. Introduction

Gradient Descent is an optimization algorithm used to minimize the loss function by updating model parameters in the opposite direction of the gradient.

Update rule:

`w_new = w_old - learning_rate * gradient`

Although Gradient Descent is widely used, it can face several optimization challenges, especially when training deep neural networks.

## 2. Learning Rate Problems

Learning rate controls the size of each parameter update.

### A. Learning Rate Too High

- Large updates can overshoot the minimum.
- The algorithm may oscillate around the minimum.
- Loss may increase instead of decreasing.
- Training can become unstable or diverge.

### B. Learning Rate Too Low

- Parameter updates become very small.
- Convergence becomes extremely slow.
- Training requires more iterations to reach a good solution.

**Conclusion:** Choosing an appropriate learning rate is important for stable and efficient convergence.

## 3. Local Minima

A local minimum is a point where the loss is lower than the loss at nearby points, but it may not be the lowest value across the entire loss landscape.

### Problem

Gradient Descent follows the negative gradient direction.

At a local minimum:

`gradient = 0`

Therefore, the algorithm may stop at a local minimum even if a better global minimum exists elsewhere.

**Important:** In deep neural networks, local minima are not always the biggest optimization problem. Many high-dimensional neural network loss landscapes contain numerous saddle points and flat regions.

## 4. Global Minimum

A global minimum is the point where the loss function achieves its lowest possible value across the entire parameter space.

The objective of optimization is to find parameters that minimize the loss.

However, Gradient Descent does not guarantee finding the global minimum for non-convex loss functions.

## 5. Saddle Points

A saddle point is a point where the gradient is zero, but the point is neither a local minimum nor a local maximum.

The loss landscape behaves differently in different directions:

- In some directions, the loss increases.
- In other directions, the loss decreases.

### Problem

Near saddle points, gradients can become very small.

Consequently, Gradient Descent may make extremely slow progress or appear stuck.

Saddle points are particularly important in high-dimensional neural networks.

## 6. Flat Regions / Plateaus

A plateau is a relatively flat region of the loss landscape where gradients are very small.

### Problem

Since Gradient Descent updates parameters using gradients:

`w_new = w_old - learning_rate * gradient`

A very small gradient results in very small parameter updates.

Consequently, training can become extremely slow.

## 7. Oscillations During Optimization

In some loss landscapes, gradients can point in directions that cause updates to repeatedly move from one side to another.

This is especially common when the loss landscape has steep curvature in one direction and shallow curvature in another.

### Problem

- Parameters may oscillate around the optimal direction.
- Convergence can become slow.
- Large learning rates can make oscillations worse.

This problem is commonly observed in narrow valleys of the loss landscape.

## 8. Vanishing Gradients

In deep neural networks, gradients are calculated using the chain rule during backpropagation.

When many small derivatives are multiplied together, gradients can become extremely small.

### Problem

- Earlier layers receive very small gradients.
- Their weights update very slowly.
- Learning in earlier layers can become difficult.

This is known as the Vanishing Gradient Problem.

It is particularly associated with deep networks using saturating activation functions such as Sigmoid and Tanh.

## 9. Summary of Problems

| Problem | Main Issue |
|---|---|
| Learning rate too high | Overshooting, oscillations, divergence |
| Learning rate too low | Slow convergence |
| Local minima | May stop at a suboptimal minimum |
| Saddle points | Small gradients can slow optimization |
| Plateaus | Very small gradients and slow progress |
| Oscillations | Unstable or inefficient updates |
| Vanishing gradients | Earlier layers learn very slowly |

## 10. Why Do We Need Better Optimizers?

Different optimizers introduce techniques to improve the optimization process.

| Optimizer | Main Idea |
|---|---|
| SGD | Updates parameters using sample or mini-batch gradients |
| Momentum | Uses accumulated gradients to reduce oscillations and accelerate progress |
| AdaGrad | Adapts learning rates using accumulated squared gradients |
| RMSprop | Uses an exponentially weighted average of squared gradients |
| Adam | Combines Momentum and RMSprop-style adaptive learning rates |
