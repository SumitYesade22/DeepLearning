# Properties of a Good Activation Function

An activation function introduces non-linearity into a Neural Network, allowing it to learn complex patterns and relationships.

While choosing an activation function, several properties should be considered.

## 1. Non-Linearity

- An activation function should introduce non-linearity into the network.
- Without non-linear activation functions, multiple layers of linear transformations can be combined into a single linear transformation.
- This limits the network to learning only linear relationships.
- Non-linear activations allow Neural Networks to learn complex patterns and decision boundaries.

**Example:** ReLU, Sigmoid, Tanh.

## 2. Differentiability

- Activation functions should be differentiable, or at least have a usable derivative almost everywhere.
- Backpropagation uses derivatives and the chain rule to calculate gradients.
- These gradients help optimizers update weights and biases.
- If derivatives are undefined or unusable across many points, gradient-based optimization becomes difficult.

**Important:** An activation function does not need to be differentiable at every single point. ReLU is not differentiable at zero, but it is differentiable almost everywhere and frameworks use a subgradient convention at zero.

## 3. Non-Saturating Behaviour

- Saturation occurs when an activation function's output approaches a limiting value.
- In saturated regions, its derivative becomes very small or approaches zero.
- During backpropagation, gradients are multiplied by activation derivatives across layers.
- Repeated multiplication by small derivatives can cause vanishing gradients, making early layers learn very slowly.

**Example: Sigmoid**

`f'(z) = sigmoid(z) * (1 - sigmoid(z))`

Its derivative approaches zero for very large positive or negative inputs.

**Example: ReLU**

`f(z) = max(0, z)`

For positive inputs, its derivative is 1, so it does not saturate on the positive side.

**Important:** ReLU can suffer from the Dying ReLU problem when neurons remain in the negative region, where their gradients are zero.

## 4. Zero-Centered Output

- Ideally, an activation function should produce outputs distributed around zero, with both positive and negative values.
- Zero-centered activations can help make gradient updates more balanced.
- Non-zero-centered activations such as Sigmoid produce only positive outputs.
- When inputs to a layer are mostly positive, gradients of its incoming weights can have correlated signs for a given training example.
- This can make optimization less efficient and contribute to zig-zagging during gradient descent.

**Example:**

- Sigmoid range: `(0, 1)` — Not zero-centered.
- Tanh range: `(-1, 1)` — Zero-centered.

**Important:** Zero-centered outputs do not guarantee faster convergence. Actual optimization also depends on the data, initialization, architecture, and optimizer.

## 5. Computational Efficiency

- Activation functions are applied repeatedly across neurons and training iterations.
- Computationally expensive functions increase training time.
- Simpler functions such as ReLU are computationally efficient.
- Efficient activations are especially useful in large and deep networks.

## 6. Stable Gradient Flow

- Activation functions should allow useful gradients to propagate through the network.
- Extremely small gradients can cause vanishing gradients.
- Extremely large gradients can contribute to unstable optimization when combined with other factors.
- Suitable activation functions, initialization methods, normalization, and architectural choices help maintain stable gradient flow.

## 7. Output Range and Suitability for the Task

The activation function should be selected according to the task and the desired output.

| Task / Layer | Common Activation | Output Range |
|---|---|---|
| Hidden layer | ReLU | `[0, +∞)` |
| Hidden layer | Leaky ReLU | `(-∞, +∞)` |
| Hidden layer | Tanh | `(-1, 1)` |
| Binary classification output | Sigmoid | `(0, 1)` |
| Multiclass classification output | Softmax | Probabilities summing to 1 |
| Regression output | Linear | `(-∞, +∞)` |

## Summary

A good activation function should ideally:

1. Introduce non-linearity.
2. Have a usable derivative for backpropagation.
3. Avoid excessive saturation.
4. Support balanced gradient updates through suitable output behaviour.
5. Be computationally efficient.
6. Maintain useful gradient flow.
7. Be appropriate for the specific task.

# Types of Activation Functions

Activation functions introduce non-linearity into Neural Networks, allowing them to learn complex patterns and relationships.

## 1. Sigmoid

### Formula

`f(x) = 1 / (1 + e^(-x))`

### Derivative

`f'(x) = f(x) * (1 - f(x))`

### Properties
- Range: `(0, 1)`
- Zero-centered: No
- Differentiable: Yes
- Saturating: Yes
- Derivative range: `(0, 0.25]`

### Advantages
- Smooth and differentiable.
- Output can be interpreted as probability in binary classification.
- Useful when output needs to lie between 0 and 1.

### Disadvantages
- Suffers from vanishing gradients for very large positive or negative inputs.
- Not zero-centered, which can make optimization less efficient.
- Exponential computation is more expensive than ReLU.

### Where is it used?
- Output layer of binary classification.
- Output layer of multilabel classification (one sigmoid per label).
- Gates in LSTM and GRU architectures.

---

## 2. Tanh (Hyperbolic Tangent)

### Formula

`f(x) = (e^x - e^(-x)) / (e^x + e^(-x))`

### Derivative

`f'(x) = 1 - tanh²(x)`

### Properties
- Range: `(-1, 1)`
- Zero-centered: Yes
- Differentiable: Yes
- Saturating: Yes
- Derivative range: `(0, 1]`

### Advantages
- Zero-centered output allows both positive and negative activations.
- Often provides better optimization behaviour than Sigmoid in hidden layers.
- Smooth and differentiable.

### Disadvantages
- Suffers from vanishing gradients at extreme positive and negative inputs.
- More computationally expensive than ReLU.
- Saturation can slow down learning in deep networks.

### Where is it used?
- Hidden layers in some Neural Networks.
- Traditional RNNs.
- Candidate-state computations in LSTM and GRU.

---

## 3. ReLU (Rectified Linear Unit)

### Formula

`f(x) = max(0, x)`

### Derivative

`f'(x) = 1` if `x > 0`

`f'(x) = 0` if `x < 0`

At `x = 0`, the derivative is undefined. Frameworks use a chosen subgradient convention, commonly 0.

### Properties
- Range: `[0, +∞)`
- Zero-centered: No
- Differentiable: Almost everywhere
- Saturating: No on the positive side; zero gradient on the negative side.

### Advantages
- Computationally efficient.
- Helps reduce vanishing-gradient problems on the positive side.
- Produces sparse activations because negative inputs become zero.
- Works well in deep feedforward networks and CNNs.

### Disadvantages
- Dying ReLU problem: Neurons can get stuck outputting zero for negative inputs.
- Not zero-centered.
- Negative inputs receive zero gradient.

### Where is it used?
- Hidden layers of MLPs.
- CNNs.
- General-purpose deep feedforward networks.

---

## 4. Leaky ReLU

### Formula

`f(x) = x` if `x > 0`

`f(x) = alpha * x` if `x <= 0`

Where alpha is a small positive constant, commonly 0.01.

### Derivative

`f'(x) = 1` if `x > 0`

`f'(x) = alpha` if `x < 0`

At `x = 0`, the derivative is undefined when alpha differs from 1.

### Properties
- Range: `(-∞, +∞)`
- Zero-centered: Not guaranteed.
- Differentiable: Almost everywhere.
- Saturating: No on either linear branch.

### Advantages
- Allows a small non-zero gradient for negative inputs.
- Reduces the risk of dying ReLU.
- Computationally efficient.

### Disadvantages
- Negative slope is usually fixed and may not be optimal for every problem.
- Does not guarantee zero-centered activations.
- Does not automatically perform better than ReLU.

### Where is it used?
- Hidden layers in MLPs and CNNs.
- GAN architectures, especially discriminator networks in some designs.

---

## 5. PReLU (Parametric ReLU)

### Formula

`f(x) = x` if `x > 0`

`f(x) = alpha * x` if `x <= 0`

**Difference:** Alpha is a learnable parameter instead of a fixed constant.

### Derivative

`f'(x) = 1` if `x > 0`

`f'(x) = alpha` if `x < 0`

At `x = 0`, the derivative is undefined when alpha differs from 1.

### Properties
- Range: `(-∞, +∞)`
- Zero-centered: Not guaranteed.
- Differentiable: Almost everywhere.
- Saturating: No on either linear branch.

### Advantages
- Negative slope is learned during training.
- More flexible than Leaky ReLU.
- Can adapt negative-side behaviour to the dataset.

### Disadvantages
- Introduces additional trainable parameters.
- May increase overfitting risk, especially with limited data.
- Additional flexibility does not guarantee better performance.

### Where is it used?
- CNN architectures.
- Computer vision models where learning the negative slope may improve performance.

---

## 6. ELU (Exponential Linear Unit)

### Formula

`f(x) = x` if `x > 0`

`f(x) = alpha * (e^x - 1)` if `x <= 0`

### Derivative

`f'(x) = 1` if `x > 0`

`f'(x) = alpha * e^x` if `x < 0`

At `x = 0`:
- Left derivative = alpha
- Right derivative = 1

Therefore, ELU is differentiable at zero when `alpha = 1`.

### Properties
- Range: `(-alpha, +∞)`
- Zero-centered: Not guaranteed, but negative outputs can bring mean activations closer to zero.
- Differentiable: Yes when alpha = 1; otherwise generally not at zero.
- Saturating: Negative side saturates; positive side does not.

### Advantages
- Produces negative outputs, unlike ReLU.
- Can make mean activations closer to zero.
- Has non-zero gradients for negative inputs.
- Can reduce the dying ReLU problem.

### Disadvantages
- Uses exponential computation, making it more expensive than ReLU.
- Negative side saturates, so very negative inputs can still have vanishing gradients.
- Requires choosing an alpha parameter.

### Where is it used?
- Hidden layers in deep Neural Networks.
- Architectures where negative activations and smoother negative-side behaviour are useful.

---

## 7. SELU (Scaled Exponential Linear Unit)

### Formula

`f(x) = lambda_scale * x` if `x > 0`

`f(x) = lambda_scale * alpha * (e^x - 1)` if `x <= 0`

Standard constants:

- `alpha ≈ 1.6733`
- `lambda_scale ≈ 1.0507`

### Derivative

`f'(x) = lambda_scale` if `x > 0`

`f'(x) = lambda_scale * alpha * e^x` if `x < 0`

At `x = 0`:
- Left derivative = `lambda_scale * alpha`
- Right derivative = `lambda_scale`

Since alpha is not 1, SELU is not differentiable at zero.

### Properties
- Range: Approximately `(-1.758, +∞)`
- Zero-centered: Designed to encourage activations towards zero mean under specific conditions.
- Differentiable: Almost everywhere.
- Saturating: Negative side saturates; positive side does not.

### Advantages
- Designed for self-normalizing Neural Networks.
- Can help maintain approximately zero mean and unit variance of activations across layers.
- Can reduce the need for explicit normalization layers under suitable conditions.

### Disadvantages
- Self-normalizing behaviour depends on specific architectural and initialization conditions.
- Requires LeCun normal initialization for its intended behaviour.
- Alpha Dropout is recommended instead of ordinary Dropout when preserving self-normalizing properties.
- More computationally expensive than ReLU.

### Where is it used?
- Self-normalizing feedforward Neural Networks.
- Fully connected networks designed around SELU's assumptions.

---

# 8. Complete Comparison

| Activation | Range | Zero-centered | Differentiable at 0? |
|---|---|---|---|
| Sigmoid | (0, 1) | No | Yes |
| Tanh | (-1, 1) | Yes | Yes |
| ReLU | [0, +∞) | No | No |
| Leaky ReLU | (-∞, +∞) | Not guaranteed | No, if alpha != 1 |
| PReLU | (-∞, +∞) | Not guaranteed | No, if alpha != 1 |
| ELU | (-alpha, +∞) | Not guaranteed | Yes, if alpha = 1 |
| SELU | Approx. (-1.758, +∞) | Designed to be | No |

# 9. Which Activation Function Should You Choose?

| Situation | Common Choice |
|---|---|
| Binary classification output | Sigmoid |
| Multiclass classification output | Softmax |
| Hidden layers in general MLP | ReLU |
| Hidden layers with dying ReLU concerns | Leaky ReLU |
| Learnable negative slope needed | PReLU |
| Smooth negative-side activation desired | ELU |
| Self-normalizing network | SELU |
| Traditional RNN hidden state | Tanh |

# 10. Important Interview Differences

1. **Leaky ReLU vs PReLU:** Leaky ReLU has a fixed negative slope; PReLU learns that slope.
2. **ELU vs ReLU:** ELU produces negative outputs and has a smooth negative branch; ReLU outputs zero for negative inputs.
3. **SELU vs ELU:** SELU is a scaled version designed for self-normalizing networks, with specific initialization and architecture requirements.
4. **Tanh vs Sigmoid:** Tanh is zero-centered, but both can suffer from vanishing gradients.
5. **ReLU vs Leaky ReLU:** Leaky ReLU allows a small gradient on the negative side, reducing the risk of dead neurons.

**Note:** No single activation function is best for every problem. Selection depends on architecture, dataset, optimization behaviour and task requirements.