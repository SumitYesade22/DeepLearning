# Transformer Encoder

## 1. Overview

The Transformer Encoder converts an input sequence into contextualized representations.

Unlike RNNs and LSTMs, the Transformer Encoder does not process tokens sequentially. It uses **Self-Attention** to capture relationships between different tokens in the input sequence.
![alt text](../images/transformer.png)
### Encoder Pipeline

1. Tokenization
2. Input Embedding
3. Positional Encoding
4. Multi-Head Self-Attention
5. Add & Norm (Residual Connection + Layer Normalization)
6. Feed Forward Neural Network
7. Add & Norm (Residual Connection + Layer Normalization)

The above encoder layer is repeated N times (typically 6 layers in the original Transformer Base architecture).
![alt text](../images/high-level.png)
---

## 2. Tokenization

**What happens?**

The input sentence is converted into smaller units called tokens.

Example:

```text
Input: "How are you"

Tokens: ["How", "are", "you"]
```

Each token is then mapped to a unique integer ID using the tokenizer's vocabulary.

```text
["How", "are", "you"] → [101, 205, 306]
```

*The IDs above are illustrative.*

**Why do we need it?**

Neural networks cannot directly process text. They operate on numerical representations.

Therefore, tokenization converts text into discrete units that can be mapped to numerical vectors.

**Output:** A sequence of token IDs.

---

## 3. Input Embedding

**What happens?**

Each token ID is converted into a dense numerical vector using an Embedding Layer.

For example, assume:

```text
"How"  → E1 (512 dimensions)
"are"  → E2 (512 dimensions)
"you"  → E3 (512 dimensions)
```

Therefore, the input representation has the shape:

```text
(sequence_length, d_model)

Example: (3, 512)
```

Each token gets its own learnable embedding vector.

**Why do we need it?**

Token IDs are just arbitrary identifiers. Their numerical values do not represent semantic meaning.

An embedding layer maps these IDs into continuous vector representations that the model can learn from.

**Output:** A sequence of embedding vectors.
---

## 4. Positional Encoding

**Problem:**

Self-Attention does not inherently understand the order of tokens.
![alt text](../images/positional-embedding.png)
For example:

```text
"Dog bites man"
"Man bites dog"
```

Both sentences contain the same words, but their meanings are different because the word positions change.

**What happens?**

Positional Encoding adds positional information to each token's embedding.

```text
Final Input Representation = Token Embedding + Positional Encoding
```

For example:

```text
X1 = E1 + P1
X2 = E2 + P2
X3 = E3 + P3
```

Where:

- E1, E2, E3 = Token Embeddings
- P1, P2, P3 = Positional Encodings
- X1, X2, X3 = Final Input Representations

Each positional encoding has the same dimension as the embedding (512 in this example).

### Why do we need it?

It provides information about the position of each token in the sequence.

Without positional information, the model would not inherently distinguish different token arrangements.

### Sinusoidal Positional Encoding

The original Transformer paper uses sine and cosine functions to generate positional encodings.

```text
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))

PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

Where:

- pos = Position of the token
- i = Dimension index
- d_model = Embedding dimension (512 in the original Base configuration)

**Output:** Position-aware token representations.

---
![alt text](../images/embedding.png)

## 5. Multi-Head Self-Attention

This is the core component of the Transformer Encoder.
![alt text](../images/mutihead.png)
### 5.1 Self-Attention

**What happens?**

Each token looks at all the tokens in the input sequence, including itself, to determine how much attention it should give to each token.

Example:

```text
Input: "How are you"
```

When processing the token "How", the model can attend to:

- How
- are
- you

Similarly, "are" and "you" can also attend to every token.

This allows each token to gather contextual information from the entire input sequence.

### 5.2 Query, Key and Value (Q, K, V)

Self-Attention creates three different representations from each input vector using learnable weight matrices.

```text
Q = X × WQ

K = X × WK

V = X × WV
```

Where:

- Query (Q): Represents what information a token is looking for.
- Key (K): Represents what information a token offers for matching.
- Value (V): Contains the information that will be aggregated.

### 5.3 Attention Scores

The Query of one token is compared with the Keys of all tokens.

```text
Attention Scores = Q × Kᵀ
```

The scores indicate how relevant other tokens are to the current token.

The scores are divided by the square root of the key dimension to control their magnitude.

```text
Scaled Scores = (Q × Kᵀ) / √d_k
```

Softmax converts these scores into attention weights.

```text
Attention Weights = Softmax(Scaled Scores)
```

These weights are then multiplied by the Value vectors.

```text
Attention Output = Attention Weights × V
```

**Why do we need Self-Attention?**

It allows the model to capture relationships between tokens, regardless of their distance in the sequence.

For example, a token can directly gather information from another token even if they are far apart.

### 5.4 Multi-Head Attention

**What happens?**

Instead of performing attention only once, the Transformer performs multiple attention operations called heads.

Each head has its own learnable Query, Key and Value projections.

```text
Head 1 = Attention(Q1, K1, V1)

Head 2 = Attention(Q2, K2, V2)

...

Head h = Attention(Qh, Kh, Vh)
```

The outputs of all heads are concatenated and passed through a final linear projection.

```text
MultiHead(Q, K, V) = Concat(Head1, ..., Headh) × WO
```

In the original Transformer Base configuration:

```text
d_model = 512
Number of heads = 8
d_k = 64
d_v = 64
```

Each head can learn different attention patterns and relationships.

**Why do we need multiple heads?**

A single attention operation may not capture all relevant relationships effectively.

Multiple heads allow the model to learn different types of relationships simultaneously.

For example, different heads may learn to focus on syntactic relationships, semantic relationships or other contextual patterns.

**Output:** A contextualized representation for every input token.

The output dimension remains 512 per token.

---
![alt text](../images/layer-normalization.png)
## 6. Add & Norm (After Multi-Head Attention)

This block consists of two operations:

1. Residual Connection (Add)
2. Layer Normalization (Norm)

### 6.1 Residual Connection

**What happens?**

The original input to the Multi-Head Attention block is added to its output.

```text
Z' = X + MultiHeadAttention(X)
```

Here:

- X = Input to the attention sublayer
- MultiHeadAttention(X) = Attention output
- Z' = Residual output

**Why do we need it?**

As the network becomes deeper, learning can become difficult due to vanishing gradients and optimization issues.

Residual connections provide a direct path for information and gradients to flow through the network.

They also allow the model to learn modifications to the original representation rather than having to reconstruct the entire representation.

### 6.2 Layer Normalization

**What happens?**

Layer Normalization normalizes the features of each token representation.

For each token, it calculates the mean and variance across its feature dimensions.

```text
LayerNorm(Z') = γ × (Z' - μ) / √(σ² + ε) + β
```

Where:

- μ = Mean of the features
- σ² = Variance of the features
- γ = Learnable scaling parameter
- β = Learnable shifting parameter
- ε = Small constant for numerical stability

**Why do we need it?**

It helps maintain stable activation distributions during training and improves optimization.

**Output:** Normalized contextualized representations.

For the original Post-LayerNorm architecture:

```text
Z = LayerNorm(X + MultiHeadAttention(X))
```

---

## 7. Feed Forward Neural Network (FFN)
![alt text](../images/FNN-encoder.png)
**What happens?**

After Multi-Head Attention, each token representation independently passes through the same Feed Forward Neural Network.

The original Transformer uses two linear layers with a ReLU activation between them.

```text
FFN(x) = ReLU(x × W1 + b1) × W2 + b2
```

### Architecture

In the original Transformer Base configuration:

```text
Input Dimension: 512

First Linear Layer:
512 → 2048

ReLU Activation:
2048 → 2048

Second Linear Layer:
2048 → 512

Final Output Dimension: 512
```

### Why do we need FFN?

Multi-Head Attention allows tokens to exchange information and gather contextual information from other tokens.

The Feed Forward Network then performs additional nonlinear transformations on each token's contextualized representation.

It increases the model's capacity to learn complex feature transformations.

**Important:**

- Attention operates across tokens.
- FFN operates independently on each token.
- The same FFN weights are shared across all token positions.
- Different encoder layers have their own FFN parameters.

**Output:** Transformed token representations with the same dimension (512).

---

## 8. Add & Norm (After Feed Forward Network)

Similar to the previous Add & Norm block, another residual connection and Layer Normalization are applied.

**What happens?**

The input to the FFN is added to its output.

```text
FFN Residual = Z + FFN(Z)
```

Then Layer Normalization is applied.

```text
Final Output = LayerNorm(Z + FFN(Z))
```

**Why do we need it?**

- Residual connection helps preserve information and improve gradient flow.
- Layer Normalization helps stabilize training.
- Both operations support training deeper Transformer architectures.

**Output:** Final representation of the encoder layer.

---

## 9. Stacking Encoder Layers (N ×)

The complete Encoder Layer is repeated N times.

The original Transformer Base architecture uses 6 encoder layers.

```text
Input
  ↓
Encoder Layer 1
  ↓
Encoder Layer 2
  ↓
Encoder Layer 3
  ↓
Encoder Layer 4
  ↓
Encoder Layer 5
  ↓
Encoder Layer 6
  ↓
Final Encoder Representations
```

**What happens?**

The output of one encoder layer becomes the input of the next encoder layer.

Every layer contains:

1. Multi-Head Self-Attention
2. Add & Norm
3. Feed Forward Network
4. Add & Norm

**Why do we stack multiple layers?**

Each layer can learn progressively more complex contextual representations.

The first layers can learn relatively local or basic relationships, while deeper layers can build more complex contextual representations.

This is a general intuition, not a strict rule that every layer learns one specific type of feature.

---

## 10. Final Encoder Output

After passing through all N encoder layers, we obtain the final contextualized representations.

For example:

```text
Input: "How are you"

Final Encoder Output:

H1 → 512-dimensional vector
H2 → 512-dimensional vector
H3 → 512-dimensional vector
```

Overall shape:

```text
(sequence_length, d_model)

Example: (3, 512)
```

**What does the final output represent?**

Each token now has a contextualized representation that incorporates information from the other tokens in the input sequence.

### How does the Decoder use this output?

In the original Encoder-Decoder Transformer:

- The Decoder's Cross-Attention uses the Encoder outputs as Keys (K) and Values (V).
- The Decoder's current representations generate Queries (Q).

This allows the Decoder to retrieve relevant information from the input sequence while generating the output.

