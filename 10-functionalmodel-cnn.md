#  Keras Functional API (Non-Linear Models)

In Keras, there are two primary ways to build neural networks: the **Sequential API** and the **Functional API**. While the Sequential API is great for simple, linear stacks of layers, the **Functional API** (`tf.keras.Model`) is used to build complex, non-linear model architectures.

---

##  The Issue: Limitations of the Sequential Model

A `Sequential` model assumes a strict, single-line flow of data:  
`Input -> Layer 1 -> Layer 2 -> Output`

However, real-world deep learning architectures break this linear flow and cannot be built using `Sequential` when you need:

1. **Multiple Inputs:** Processing different data modalities simultaneously (e.g., feeding both image data and tabular metadata into one model).
2. **Multiple Outputs:** Predicting multiple targets from a single input (e.g., predicting both `age` and `gender` from a single face image).
3. **Skip Connections (Residual Networks):** In very deep networks, gradients diminish during backpropagation (*Vanishing Gradient Problem*), preventing early layers from updating their weights properly. Skip connections allow data to bypass intermediate layers.
4. **Shared Layers:** Reusing the exact same layer instance across multiple inputs (e.g., Siamese Networks for signature or face verification).

---

##  The Solution: Keras Functional API

The Functional API treats every layer as a callable **function** that takes a tensor as input and returns a tensor as output. 

By explicitly connecting layers together, you can build **Directed Acyclic Graphs (DAGs)**—allowing branches to split, merge, and skip layers freely.

---

##  Short Code Demos

### 1. Basic Functional Model
```python
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.models import Model

# 1. Define input tensor
inputs = Input(shape=(10,))

# 2. Chain layers like functions
x = Dense(64, activation='relu')(inputs)
x = Dense(32, activation='relu')(x)
outputs = Dense(1, activation='sigmoid')(x)

# 3. Instantiate the model
model = Model(inputs=inputs, outputs=outputs)
```

### 2. Multi-Input & Skip Connection Demo
```python
from tensorflow.keras.layers import Input, Dense, Concatenate, Add
from tensorflow.keras.models import Model

# Define two separate inputs
input_img = Input(shape=(32,), name="Image_Features")
input_tab = Input(shape=(10,), name="Tabular_Features")

# Branch 1: With a Skip Connection (ResNet style)
x1 = Dense(64, activation='relu')(input_img)
x2 = Dense(64, activation='relu')(x1)
skip = Add()([x1, x2])  # Bypasses x2 to preserve gradients for early layers

# Branch 2: Standard dense path
y = Dense(64, activation='relu')(input_tab)

# Merge both branches and produce output
merged = Concatenate()([skip, y])
output = Dense(1, activation='sigmoid')(merged)

# Create the non-linear model
model = Model(inputs=[input_img, input_tab], outputs=output)
```

---

## Sequential vs. Functional API

| Feature | Sequential API | Functional API |
| :--- | :--- | :--- |
| **Architecture Topology** | Linear (Single stack) | Non-Linear (Branching & Merging) |
| **Multiple Inputs / Outputs** |  Not supported | Supported |
| **Skip Connections** | Not supported | Supported |
| **Layer Sharing** | Not supported | Supported |
| **Transfer Learning** | Limited | Ideal for custom heads & feature extraction |
