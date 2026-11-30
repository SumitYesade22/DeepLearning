# Convolutional Neural Networks (CNN)

## 1. Convolution Layer

A Convolution Layer is the primary feature-extraction layer in a CNN. It extracts spatial features from images using learnable filters (kernels).

### What does it detect?

Different convolution layers can learn different patterns:

- Early layers: Edges, lines and corners.
- Intermediate layers: Textures and shapes.
- Deeper layers: Complex patterns and object parts.

### Filter / Kernel

A filter (kernel) is a small matrix of learnable weights that slides over the input image.

Example of a 3 × 3 kernel:

```text
1   0  -1
1   0  -1
1   0  -1
```

### How Convolution Works

1. Place the filter over a region of the input image.
2. Perform element-wise multiplication between the filter and image region.
3. Sum all the multiplication results.
4. Store the result at the corresponding output position.
5. Slide the filter and repeat the operation.

The resulting output is called a **Feature Map**.

### Feature Map

A feature map represents the responses produced by applying a filter to different image regions.

- Strong activations indicate regions that match the learned filter pattern.
- Different filters learn different features.
- Each filter produces one feature map.

**Important:** CNN filters are not usually manually designed. Their weights are learned during training using backpropagation and an optimizer.

### Multiple Filters

If a convolution layer uses 32 filters, it generates 32 output feature maps.

Each filter can learn to detect different patterns.

---

## 2. Padding

Padding means adding extra pixels around the borders of an input image or feature map.

Zero padding is commonly used, where the added pixels have value 0.

### Why Padding?

Without padding:

- Output dimensions decrease after convolution.
- Border pixels participate in fewer convolution operations.
- Repeated convolutions can rapidly reduce spatial dimensions.

Padding helps control output dimensions and allows filters to cover border regions.

### Types of Padding

#### A. Valid Padding

- No padding is added.
- Output dimensions decrease.

Example:

```text
Input:  5 × 5
Kernel: 3 × 3
Stride: 1
Padding: 0

Output: 3 × 3
```

#### B. Same Padding

- Padding is added to preserve spatial dimensions when stride = 1.
- Output height and width remain equal to input height and width.

Example:

```text
Input:  5 × 5
Kernel: 3 × 3
Stride: 1
Padding: 1

Output: 5 × 5
```

### Difference

| Valid Padding | Same Padding |
|---|---|
| No padding | Padding is added |
| Output size decreases | Preserves spatial dimensions for stride 1 |
| Less border coverage | Allows convolution at border regions |

---

## 3. Stride

Stride determines how many pixels the filter moves horizontally and vertically during convolution.

### Stride = 1

The filter moves one pixel at a time.

- More convolution positions.
- Larger output feature map.
- More computation.

### Stride = 2

The filter moves two pixels at a time.

- Fewer convolution positions.
- Smaller output feature map.
- Less computation.

### Effect of Stride

Increasing stride generally reduces the spatial dimensions of the output.

---

## 4. Output Dimension Formula

The output dimension of a convolution operation is:

```text
Output = floor((N - F + 2P) / S) + 1
```

Where:

- N = Input dimension
- F = Filter / Kernel size
- P = Padding on each side
- S = Stride

### Example

```text
Input = 32 × 32
Kernel = 3 × 3
Padding = 1
Stride = 1

Output = floor((32 - 3 + 2(1)) / 1) + 1

Output = 32 × 32
```

Apply the formula separately to height and width.

---

## 5. Pooling Layer

Pooling is a downsampling operation applied to feature maps.

Its main purpose is to reduce spatial dimensions while retaining useful feature information.

### Why Pooling?

1. **Dimensionality Reduction:** Reduces feature map dimensions and computation.
2. **Important Feature Retention:** Retains strong or representative activations.
3. **Local Translation Invariance:** Makes the network less sensitive to small positional shifts of detected features.
4. **Spatial Abstraction:** Reduces dependence on exact pixel-level locations.

### A. Max Pooling

Selects the maximum value from each pooling window.

Example:

```text
1   3
5   2
```

Output:

```text
5
```

**Why use it?**

- Retains the strongest activation.
- Useful when strong feature detection responses are important.
- Commonly used in CNN architectures.

### B. Average Pooling

Calculates the average of all values in each pooling window.

Example:

```text
1   3
5   2
```

Output:

```text
(1 + 3 + 5 + 2) / 4 = 2.75
```

**Why use it?**

- Retains average regional activation.
- Provides smoother downsampling.
- Useful when overall regional information matters.

### C. Global Average Pooling (GAP)

Calculates the average of all values in each complete feature map.

Example:

```text
Input: 7 × 7 × 64

Each feature map: 7 × 7

Output: 1 × 1 × 64
```

It converts each feature map into a single value.

**Why use it?**

- Commonly used near the end of CNN classification networks.
- Reduces the number of inputs to fully connected layers.
- Significantly reduces trainable parameters compared with Flatten followed by a Dense layer.

### D. Global Max Pooling

Selects the maximum value from each complete feature map.

Example:

```text
Input: 7 × 7 × 64

Output: 1 × 1 × 64
```

It retains the strongest activation from each feature map.

### Pooling Comparison

| Pooling | Operation |
|---|---|
| Max Pooling | Maximum value in each window |
| Average Pooling | Average value in each window |
| Global Average Pooling | Average of the entire feature map |
| Global Max Pooling | Maximum of the entire feature map |

---

## 6. Translation Invariance and Pooling

Translation means shifting an object within an image without changing its appearance or orientation.

Example: A ball moving slightly from left to right.

Convolution is translation equivariant: shifting the input generally shifts the corresponding feature map activations.

Pooling can provide local translation invariance.

Example:

Before shift:

```text
0   9
0   0
```

After shift:

```text
0   0
0   9
```

With a 2 × 2 Max Pooling window, both produce:

```text
9
```

Thus, small positional changes within the same pooling region may produce the same pooled output.

### Limitations of Pooling

Excessive pooling can cause:

- Loss of spatial information.
- Loss of fine-grained features.
- Difficulty preserving relative positions of features.
- Reduced ability to detect small objects or details.

Therefore, pooling must be used carefully.

---

## 7. CNN Implementation Using Keras

### Convolution Layer

```python
Conv2D(
    filters=32,
    kernel_size=(3, 3),
    strides=(1, 1),
    padding="same",
    activation="relu"
)
```

| Parameter | Meaning |
|---|---|
| filters | Number of learnable filters |
| kernel_size | Dimensions of each filter |
| strides | Filter movement |
| padding | Valid or same |
| activation | Activation function applied after convolution |

### Pooling Layers

```python
# Max Pooling
MaxPooling2D(pool_size=(2, 2))

# Average Pooling
AveragePooling2D(pool_size=(2, 2))

# Global Average Pooling
GlobalAveragePooling2D()

# Global Max Pooling
GlobalMaxPooling2D()
```

---

## 8. Important Differences

| Concept | Main Purpose |
|---|---|
| Convolution | Extract spatial features |
| Filter / Kernel | Learn patterns from input |
| Feature Map | Represent filter responses |
| Padding | Control output dimensions and border coverage |
| Stride | Control filter movement |
| Pooling | Downsample feature maps |
| Max Pooling | Retain strongest activations |
| Average Pooling | Retain average activations |
| Global Average Pooling | Summarize each complete feature map |

