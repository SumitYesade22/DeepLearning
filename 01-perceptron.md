# Perceptron

## 1. What is a Perceptron?

A Perceptron is the simplest form of an Artificial Neural Network (ANN), primarily used for binary classification.

It is a linear classifier that makes predictions using a weighted sum of input features followed by an activation function.

### Components of a Perceptron

- **Input Features:** Receive input data.
- **Weights:** Determine the importance of each input feature.
- **Bias:** Shifts the decision boundary.
- **Summation Function:** Calculates the weighted sum of inputs.
- **Activation Function:** Converts the weighted sum into a class prediction.

## 2. Working of a Perceptron

A Perceptron works in the following steps:

1. Receives input features.
2. Multiplies each input by its corresponding weight.
3. Adds all weighted inputs and bias.
4. Passes the result through an activation function.
5. Produces a predicted class.

### Weighted Sum

`z = w1*x1 + w2*x2 + ... + wn*xn + b`

Where:

- `x` = Input features
- `w` = Weights
- `b` = Bias
- `z` = Weighted sum

### Activation Function

The classical Perceptron uses the Step Function.

For bipolar classification:

- If `z >= 0`, output = +1
- If `z < 0`, output = -1

The activation function converts the weighted sum into a class prediction.

## 3. Perceptron Learning Rule

Initially, weights and bias are assigned small random values.

During training:

1. The model predicts an output.
2. The predicted output is compared with the actual output.
3. If the prediction is incorrect, weights and bias are updated.
4. The process continues until the model converges or reaches the maximum number of iterations.

### Weight Update Rule

For bipolar target labels (-1, +1), when a sample is misclassified:

`w_new = w_old + η * y * x`

`b_new = b_old + η * y`

Where:

- `η` = Learning rate
- `y` = Actual class label
- `x` = Input feature vector

Correctly classified samples do not require an update under the classical Perceptron learning rule.

## 4. Mathematical Derivation of Perceptron Learning Rule

The classical Perceptron learning rule can be derived using Gradient Descent on the Perceptron Loss Function.

### Step 1: Weighted Sum

`z = w*x + b`

For bipolar target labels:

- `y = +1` represents the positive class.
- `y = -1` represents the negative class.

The classification condition is based on `y*z`.

- If `y*z > 0`: Correct classification.
- If `y*z < 0`: Incorrect classification.
- If `y*z = 0`: Prediction lies on the decision boundary.

### Step 2: Perceptron Loss Function

The Perceptron loss function is:

`L = max(0, -y*z)`

It can be understood in two cases:

**Case 1: Correctly Classified Sample**

If `y*z > 0`:

`L = max(0, negative value) = 0`

No penalty is assigned to correctly classified samples.

**Case 2: Misclassified Sample**

If `y*z < 0`:

`L = max(0, positive value) = -y*z`

The loss becomes positive for misclassified samples.

### Step 3: Substitute Weighted Sum

We know:

`z = w*x + b`

Substituting into the loss function:

`L = -y*(w*x + b)`

`L = -y*w*x - y*b`

This expression applies to misclassified samples.

### Step 4: Calculate Gradients

Differentiate the loss with respect to weights:

`dL/dw = -y*x`

Differentiate the loss with respect to bias:

`dL/db = -y`

These gradients indicate how the loss changes with respect to the weights and bias.

### Step 5: Apply Gradient Descent

The general Gradient Descent update rule is:

`w_new = w_old - η * dL/dw`

Substituting the gradient:

`w_new = w_old - η*(-y*x)`

Therefore:

`w_new = w_old + η*y*x`

Similarly, for bias:

`b_new = b_old - η * dL/db`

`b_new = b_old - η*(-y)`

Therefore:

`b_new = b_old + η*y`

### Final Perceptron Learning Rule

`w_new = w_old + η*y*x`

`b_new = b_old + η*y`

Thus, the classical Perceptron learning rule is obtained by applying Gradient Descent to the Perceptron loss function for misclassified samples.

**Important:**
- Correctly classified samples have zero loss and zero gradient.
- Misclassified samples contribute to weight and bias updates.
- The Perceptron loss is piecewise linear and non-differentiable at the decision boundary. The update uses its gradient in the misclassified region.

## 5. Numerical Example of Weight Update

Consider:

- Input: `x = [2, 3]`
- Actual label: `y = +1`
- Initial weights: `w = [1, -1]`
- Bias: `b = 0`
- Learning rate: `η = 0.1`

**Step 1: Calculate Weighted Sum**

`z = (1*2) + (-1*3) + 0`

`z = -1`

The actual label is +1, but the prediction is -1.

Therefore, the sample is misclassified.

**Step 2: Calculate Loss**

`L = max(0, -y*z)`

`L = max(0, -(1*-1))`

`L = 1`

**Step 3: Calculate Gradients**

`dL/dw = -y*x`

`dL/dw = -1*[2,3]`

`dL/dw = [-2,-3]`

`dL/db = -y = -1`

**Step 4: Update Weights**

`w_new = w_old - η*gradient`

`w_new = [1,-1] - 0.1*[-2,-3]`

`w_new = [1.2,-0.7]`

**Step 5: Update Bias**

`b_new = 0 - 0.1*(-1)`

`b_new = 0.1`

The weights and bias are updated to reduce the classification error.

## 6. Decision Boundary

A Perceptron learns a linear decision boundary that separates two classes.

For two input features:

`w1*x1 + w2*x2 + b = 0`

This represents a straight line in 2D.

For three features, the decision boundary is a plane. In higher dimensions, it is called a hyperplane.

## 7. Perceptron Loss vs Hinge Loss

Both loss functions are used in linear classification, but they have different objectives.

| Perceptron Loss | Hinge Loss |
|---|---|
| `max(0, -y*z)` | `max(0, 1-y*z)` |
| Penalizes misclassified samples | Penalizes misclassified samples and correctly classified samples within the margin |
| Classical Perceptron | Commonly used in SVM |
| No explicit margin requirement | Enforces a margin of 1 |

A correctly classified sample can still have positive Hinge Loss if its margin is less than 1.

## 8. Limitations of Perceptron

- Works only for linearly separable datasets in its classical single-layer form.
- Cannot solve non-linearly separable problems such as XOR.
- May fail to converge if the dataset is not linearly separable.
- A single Perceptron cannot learn complex nonlinear decision boundaries.

## 9. Perceptron vs Multi-Layer Perceptron (MLP)

| Perceptron | MLP |
|---|---|
| Single computational layer | Multiple computational layers |
| Linear decision boundary | Can learn nonlinear decision boundaries |
| Classical step activation | Uses nonlinear activations such as ReLU and Sigmoid |
| Cannot solve XOR | Can solve XOR |
| Simple binary classifier | Supports classification and regression |

## 10. Important Points

- Perceptron is the foundation of Artificial Neural Networks.
- Weights determine the contribution of input features.
- Bias shifts the decision boundary.
- Learning rate controls the magnitude of weight updates.
- A single-layer Perceptron cannot solve XOR because XOR is not linearly separable.
- The Perceptron learning rule can be derived using Gradient Descent on the Perceptron loss.
- Multi-Layer Perceptrons use hidden layers and nonlinear activation functions to learn complex patterns.