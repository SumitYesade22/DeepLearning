# Backpropagation in Artificial Neural Networks (ANN)

## 1. What is Backpropagation?

Backpropagation is an algorithm used to calculate the gradients of the loss function with respect to every weight and bias in a neural network.

It works by propagating the error gradients from the output layer towards the input layer using the chain rule of differentiation.

These gradients are then used by an optimizer, such as Gradient Descent or Adam, to update the network's weights and biases.

**Why do we need Backpropagation?**

A neural network makes predictions using forward propagation. However, the prediction may differ from the actual target.

Backpropagation helps determine how much each weight and bias contributed to the loss, so we can adjust them to reduce the loss.

## 2. Working of Backpropagation

The complete training process:

1. **Forward Propagation:** Generate predictions using current weights and biases.
2. **Loss Calculation:** Calculate the difference between predictions and actual targets.
3. **Backpropagation:** Calculate gradients of the loss with respect to all weights and biases.
4. **Gradient Descent:** Update weights and biases using the calculated gradients.
5. Repeat the process over multiple batches and epochs.

## 3. Important Mathematical Concepts

### Chain Rule

Backpropagation uses the chain rule to calculate derivatives through multiple layers.

If:

`L = f(g(x))`

Then:

`dL/dx = (dL/dg) * (dg/dx)`

In a neural network, the output of one layer depends on the previous layer. Therefore, the chain rule allows us to calculate how a change in an earlier weight affects the final loss.

### Gradient Descent Update Rule

`w_new = w_old - learning_rate * (dL/dw)`

`b_new = b_old - learning_rate * (dL/db)`

Where:

- `dL/dw` = Gradient of loss with respect to weight.
- `dL/db` = Gradient of loss with respect to bias.
- `learning_rate` = Controls the size of the parameter update.

**Important:** Backpropagation calculates gradients. Gradient Descent uses those gradients to update parameters.

![Backpropagation Neural Network](images/backprop.png)