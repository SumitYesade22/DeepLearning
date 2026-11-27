## 1. Early Stopping

Early Stopping is a regularization technique that stops model training when performance on the validation dataset stops improving.

### How it works
- During training, the model is evaluated on both training and validation datasets.
- Training loss generally decreases as epochs increase.
- Initially, validation loss also decreases.
- After a certain point, validation loss may start increasing, indicating possible overfitting.
- Training is stopped when validation performance stops improving.

### Key Parameters
- **Patience:** Number of consecutive epochs to wait for improvement before stopping training.
- **Monitor:** Metric used to determine when to stop, commonly `val_loss`.
- **Restore Best Weights:** Restores model weights from the epoch with the best monitored performance.

### Why does it reduce overfitting?
It prevents the model from continuing to learn patterns that improve training performance but do not generalize well to unseen data.

---

## 2. Data Scaling

Data Scaling transforms numerical features to a common scale so that features with larger numerical ranges do not dominate the optimization process.

### Common Scaling Techniques

**1. Standardization (Z-score Scaling)**

Transforms features to have approximately zero mean and unit variance.

`X_scaled = (X - mean) / standard_deviation`

**2. Min-Max Scaling**

Transforms features into a specified range, commonly [0, 1].

`X_scaled = (X - X_min) / (X_max - X_min)`

### Why is it useful in Deep Learning?
- Prevents features with large numerical ranges from dominating gradient-based optimization.
- Helps improve training stability.
- Can lead to faster and more stable convergence.
- Helps activation functions such as Sigmoid and Tanh operate in more suitable input ranges.

### Does Data Scaling Directly Reduce Overfitting?
No. Data scaling is not a direct regularization technique. It primarily improves optimization and numerical stability.

However, better optimization can indirectly affect the model's generalization. Scaling should be combined with techniques such as Early Stopping, Dropout, and L1/L2 Regularization when needed.

### Important Note
Fit the scaler only on the training dataset, then use the same fitted scaler to transform validation and test datasets.

This prevents data leakage.

## 3. Adding more data 

Adding more data helps the models to learn the patterns of the data from many aspects and thereby improving the generalization given the data is relevant 

## 4. Dropout

Dropout is a regularization technique used in Neural Networks to reduce overfitting by randomly deactivating a fraction of neurons during training.

### How does Dropout work?

- During each training iteration, Dropout randomly selects some neurons and temporarily sets their outputs to zero.
- These neurons do not participate in the forward propagation or backpropagation for that iteration.
- In the next iteration, a different set of neurons may be deactivated.
- During inference (prediction), all neurons are active.

### Why does Dropout reduce Overfitting?

Without Dropout, neurons may become overly dependent on specific other neurons, learning complex relationships that work well only on training data.

Dropout prevents excessive co-adaptation between neurons.

It encourages the network to learn more robust and independent features, improving its ability to generalize to unseen data.

### Dropout Rate

Dropout rate represents the fraction of neurons randomly deactivated during training.

Example:

- Dropout rate = 0.2 means approximately 20% of neurons are deactivated in each training iteration.
- Dropout rate = 0.5 means approximately 50% of neurons are deactivated.

### Important Points

- Dropout is applied during training, not inference.
- A dropout rate of 0 means no neurons are dropped.
- A very high dropout rate can cause underfitting because too many neurons are deactivated.
- Common dropout rates include 0.2 and 0.5, depending on the architecture and dataset.
- Dropout is generally applied to hidden layers, not necessarily the output layer.

### Inverted Dropout

During training, the outputs of the remaining active neurons are scaled by `1 / (1 - dropout_rate)`.

This maintains the expected activation magnitude.

During inference, no neurons are dropped and no additional scaling is required.

### Limitation

Dropout is not guaranteed to improve every model. Its effectiveness depends on the architecture, dataset, and dropout rate.

## 5. L2 Regularization (Weight Decay)

L2 Regularization is a technique used to reduce overfitting by adding a penalty proportional to the squared magnitude of model weights to the original loss function.

### Regularized Loss Function

`L_total = L_original + (lambda / 2) * sum(w^2)`

Where:
- `L_original` = Original training loss.
- `lambda` = Regularization strength (hyperparameter).
- `sum(w^2)` = Sum of squared model weights.

### How does it work?

- L2 Regularization penalizes large weights by adding a squared-weight penalty to the loss.
- During optimization, the model tries to minimize both the original loss and the regularization penalty.
- This encourages weights to remain small, reducing model complexity and sensitivity to individual features.
- It generally reduces the influence of less useful features by shrinking their associated weights towards zero.

### Weight Decay: Derivation

Using gradient descent:

`w_new = w_old - alpha * (dL_total / dw)`

Since:

`L_total = L_original + (lambda / 2) * sum(w^2)`

Differentiating:

`dL_total/dw = dL_original/dw + lambda*w`

Substituting:

`w_new = w_old - alpha * (dL_original/dw + lambda*w_old)`

Rearranging:

`w_new = (1 - alpha*lambda) * w_old - alpha * (dL_original/dw)`

This shows two effects:

1. The regularization term shrinks the weight by multiplying it with `(1 - alpha*lambda)`.
2. The original loss gradient updates the weight according to the prediction error.

This gradual shrinking of weights is called **Weight Decay**.

### Why does it help reduce Overfitting?

- Large weights can make predictions highly sensitive to small changes in input features.
- L2 discourages unnecessarily large weights.
- Less useful features often receive smaller weights when they do not contribute enough to reducing the original loss.
- This helps the model learn smoother relationships and reduces its tendency to fit noise in the training data.

### Lambda (λ) Trade-off

Lambda controls the strength of regularization.

- **Lambda = 0:** No regularization; model minimizes only the original loss.
- **Small Lambda:** Mild penalty; allows the model to learn while discouraging large weights.
- **Large Lambda:** Strong penalty; pushes weights towards zero and can cause underfitting if too strong.

The goal is to find a suitable lambda that balances fitting the training data and generalizing to unseen data.

### Important Points

- L2 Regularization is also known as Ridge Regularization in linear models.
- It penalizes the squared magnitude of weights.
- It generally shrinks weights towards zero but does not force them to become exactly zero.
- Bias terms are commonly excluded from regularization.
- Lambda is a hyperparameter generally selected using validation data or cross-validation.