# Forward Propagation in Artificial Neural Networks (ANN)

## 1. What is Forward Propagation?

Forward propagation is the process of passing input data through a neural network, layer by layer, to generate a prediction.

During forward propagation:
- Inputs move from the input layer towards the output layer.
- Each neuron calculates a weighted sum of its inputs.
- An activation function is applied to the weighted sum.
- The output of one layer becomes the input to the next layer.
- The final layer produces the model's prediction.

**Important:** Forward propagation calculates predictions. It does not update weights or biases.

## 2. Working of a Neuron

Each neuron performs two main operations:

**Step 1: Weighted Sum**

`z = w1*x1 + w2*x2 + ... + wn*xn + b`

Where:
- `x` = Input features
- `w` = Weights associated with inputs
- `b` = Bias
- `z` = Weighted sum

**Step 2: Activation Function**

`a = f(z)`

Where:
- `f` = Activation function
- `a` = Neuron's output (activation)

The activation function transforms the weighted sum before passing it to the next layer.

## 3. Forward Propagation Through Multiple Layers

Consider a neural network with:
- Input layer: 3 features
- Hidden layer 1: 2 neurons
- Hidden layer 2: 2 neurons
- Output layer: 1 neuron

The calculations happen in the following sequence:

**Input Layer → Hidden Layer 1**

`Z1 = XW1 + b1`

`A1 = f(Z1)`

**Hidden Layer 1 → Hidden Layer 2**

`Z2 = A1W2 + b2`

`A2 = f(Z2)`

**Hidden Layer 2 → Output Layer**

`Z3 = A2W3 + b3`

`A3 = g(Z3)`

Here:
- `W1, W2, W3` = Weight matrices
- `b1, b2, b3` = Bias vectors
- `Z` = Weighted sums before activation
- `A` = Outputs after activation
- `f` = Hidden-layer activation function
- `g` = Output-layer activation function

`A3` represents the final prediction.

## 4. Numerical Example

Consider a neuron with:

- `x1 = 2`, `x2 = 3`
- `w1 = 0.5`, `w2 = 0.2`
- `b = 0.1`
- Activation function: ReLU

**Step 1: Calculate weighted sum**

`z = (2 * 0.5) + (3 * 0.2) + 0.1`

`z = 1 + 0.6 + 0.1 = 1.7`

**Step 2: Apply ReLU**

`ReLU(z) = max(0, z)`

`a = max(0, 1.7) = 1.7`

Therefore, the neuron's output is `1.7`.

This output can become an input to neurons in the next layer.

## 5. Forward Propagation in Different Tasks

The output activation function depends on the problem being solved.

| Problem | Output Layer | Activation | Output |
|---|---|---|---|
| Binary Classification | 1 neuron | Sigmoid | Probability between 0 and 1 |
| Multiclass Classification | K neurons | Softmax | Class probabilities |
| Multilabel Classification | K neurons | Sigmoid | Independent probabilities |
| Regression | 1 or more neurons | Linear | Continuous value(s) |

## 6. Forward Propagation vs Backpropagation

| Forward Propagation | Backpropagation |
|---|---|
| Moves from input to output | Calculates gradients from output towards earlier layers |
| Generates predictions | Calculates how weights and biases contributed to the loss |
| Uses current weights and biases | Uses gradients to determine how parameters should change |
| Calculates activations at each layer | Computes gradients using the chain rule |

**Complete Training Cycle:**

1. Forward Propagation: Generate predictions.
2. Loss Calculation: Compare predictions with actual targets.
3. Backpropagation: Calculate gradients of the loss with respect to weights and biases.
4. Optimizer: Update weights and biases using the gradients.
5. Repeat for multiple batches and epochs.

## 7. Important Points

- Forward propagation is also called the forward pass.
- Every neuron has its own weights and bias.
- Each layer's output becomes the next layer's input.
- Activation functions introduce non-linearity into the network.
- Forward propagation does not learn or update parameters by itself.
- Initial predictions are generated using the initial weights and biases; training improves them through repeated optimization.