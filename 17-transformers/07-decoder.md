# Transformer Decoder Architecture (Training)

## 1. Target Tokenization

The target sentence is tokenized into smaller units (tokens).

**Example:**

Target sentence: `Mai tumse pyaar karta hu`

Tokenization:
```text
[Mai, tumse, pyaar, karta, hu]
```

Each token is converted into a unique Token ID using the tokenizer vocabulary.

## 2. Shift Right (Teacher Forcing)

During training, the target sequence is shifted right by one position.

**Original target sequence (Labels):**
```text
[Mai, tumse, pyaar, karta, hu, <EOS>]
```

**Decoder input:**
```text
[<BOS>, Mai, tumse, pyaar, karta, hu]
```

Here:
- `<BOS>`: Beginning of Sequence.
- `<EOS>`: End of Sequence.
- Decoder input contains the previous ground-truth tokens.
- Labels contain the correct next tokens.

This technique is called **Teacher Forcing**.

| Decoder Input | Expected Output |
|---|---|
| `<BOS>` | Mai |
| `<BOS> Mai` | tumse |
| `<BOS> Mai tumse` | pyaar |
| `<BOS> Mai tumse pyaar` | karta |
| `<BOS> Mai tumse pyaar karta` | hu |

## 3. Embedding Layer

Each decoder input Token ID is converted into a dense vector using a learned embedding matrix.

For example:

```text
<BOS>  → X1
Mai    → X2
tumse  → X3
pyaar  → X4
karta  → X5
```

These vectors represent the tokens in a continuous vector space.

## 4. Positional Encoding

Since Transformer does not use recurrence, positional information is added to token embeddings.

```text
Input Representation = Token Embedding + Positional Encoding
```

This helps the model understand the order of tokens.

## 5. Masked Multi-Head Self-Attention

The decoder uses Masked Multi-Head Self-Attention to capture relationships between target tokens.

### Query, Key and Value

Each input representation is projected into three vectors:

```text
Q = X × Wq
K = X × Wk
V = X × Wv
```

### Causal Masking

A causal mask prevents each position from accessing future target tokens.

For example:

| Position | Tokens it can attend to |
|---|---|
| 1 | `<BOS>` |
| 2 | `<BOS>, Mai` |
| 3 | `<BOS>, Mai, tumse` |
| 4 | `<BOS>, Mai, tumse, pyaar` |

Future positions are masked by assigning their attention scores negative infinity before Softmax.

### Scaled Dot-Product Attention

```text
Attention(Q,K,V) = Softmax(QKᵀ / √dk) × V
```

Multiple attention heads independently calculate attention and their outputs are concatenated and projected.

**Purpose:** Capture relationships between previously available target tokens without leaking future information.

## 6. Add & Layer Normalization

The attention output is combined with its original input through a residual connection.

```text
Output = LayerNorm(Input + AttentionOutput)
```

- Residual connection helps preserve original information.
- Layer Normalization stabilizes the representations.

## 7. Cross-Attention (Encoder-Decoder Attention)

Cross-Attention allows the decoder to retrieve relevant information from the encoder output.

**Source of Q, K and V:**

```text
Q = Decoder Representation × Wq

K = Encoder Output × Wk

V = Encoder Output × Wv
```

Here:
- Query comes from the decoder.
- Key and Value come from the encoder.

### Attention Calculation

```text
CrossAttention = Softmax(QKᵀ / √dk) × V
```

Each decoder position generates its own attention distribution over encoder positions.

**Purpose:** Retrieve relevant source-sentence information while generating the target sentence.

## 8. Add & Layer Normalization

The Cross-Attention output is combined with its input.

```text
Output = LayerNorm(Input + CrossAttentionOutput)
```

## 9. Feed Forward Network (FFN)

The FFN independently processes each token representation.

It consists of two linear transformations with a non-linear activation in between.

```text
FFN(x) = W2 × GELU(W1x + b1) + b2
```

### Components

1. First Linear Layer:
   - Expands the representation dimension.
   - Example: 512 → 2048.

2. GELU Activation:
   - Introduces non-linearity.
   - Helps the network learn complex patterns.

3. Second Linear Layer:
   - Projects the representation back to its original dimension.
   - Example: 2048 → 512.

## 10. Add & Layer Normalization

The FFN output is combined with its input.

```text
Output = LayerNorm(Input + FFNOutput)
```

This completes one Decoder layer.

The Transformer decoder can contain multiple stacked decoder layers. The output of one layer becomes the input of the next layer.

Each decoder layer repeats:

```text
Masked Self-Attention
        ↓
Add & Norm
        ↓
Cross-Attention
        ↓
Add & Norm
        ↓
Feed Forward Network
        ↓
Add & Norm
```

## 11. Final Linear Layer

After the last decoder layer, the final contextual representations are passed through a Linear layer.

```text
Logits = DecoderOutput × Wvocab + bvocab
```

This layer projects each token representation into the vocabulary dimension.

**Example:**

- Target sequence length = 5
- Vocabulary size = 10,000
- Decoder hidden dimension = 512

Output shape:

```text
(5, 10000)
```

Each position produces 10,000 logits, one for each vocabulary token.

## 12. Softmax Layer

Softmax converts the logits into probability distributions.

```text
P(token_i) = exp(logit_i) / Σ exp(logit_j)
```

For every decoder position, Softmax produces a probability distribution over the entire vocabulary.

**Example:**

| Token | Probability |
|---|---:|
| Mai | 0.70 |
| tumse | 0.10 |
| pyaar | 0.15 |
| karta | 0.05 |

The probability distribution represents the model's predicted next-token probabilities.

## 13. Loss Calculation

During training, predicted probabilities are compared against the correct target tokens.

Categorical Cross-Entropy:

```text
Loss = -log(P(correct_token))
```

For example, if the correct token is `Mai` and its predicted probability is 0.70:

```text
Loss = -log(0.70)
     = 0.357
```

Loss is calculated separately for every target position.

The individual losses are aggregated (typically averaged over non-padding target tokens).

```text
Total Loss = (L1 + L2 + ... + Ln) / n
```

## 14. Backpropagation and Parameter Updates

The calculated loss is used to compute gradients through backpropagation.

An optimizer such as Adam updates the model parameters to minimize the loss.

Parameters updated include:
- Token embeddings.
- Attention projection matrices (Wq, Wk, Wv, Wo).
- Feed Forward Network weights.
- Final vocabulary projection weights.
- Other learnable parameters.

---

## Important: Training vs Inference

| Training | Inference |
|---|---|
| Teacher Forcing is used. | Model-generated previous tokens are used. |
| Ground-truth previous tokens are provided. | Previous predictions are fed back. |
| All target positions are processed in parallel. | Autoregressive generation is sequential. |
| Future tokens are blocked using causal masking. | Future tokens do not exist yet. |
| Loss and backpropagation are performed. | Normally no loss or backpropagation. |

**Key Point:** During Transformer training, all target positions produce their vocabulary probability distributions in parallel in a single forward pass. Causal masking ensures that each position can only access permitted previous tokens.

## Complete Decoder Pipeline

```text
Target Sentence
      ↓
Tokenization
      ↓
Shift Right (Teacher Forcing)
      ↓
Token Embedding
      ↓
Positional Encoding
      ↓
Masked Multi-Head Self-Attention
      ↓
Add & Norm
      ↓
Cross-Attention
      ↓
Add & Norm
      ↓
Feed Forward Network
      ↓
Add & Norm
      ↓
[Repeat for N Decoder Layers]
      ↓
Final Linear Layer
      ↓
Softmax
      ↓
Vocabulary Probability Distributions
      ↓
Cross-Entropy Loss
      ↓
Backpropagation + Optimizer
```

# Transformer Decoder – Inference

## 1. Introduction

Inference is the process of generating output tokens using a trained Transformer model on a new input sequence.

Unlike training, inference generates tokens autoregressively, i.e., one token at a time.

## 2. Step-by-Step Inference Process

Consider:

- Source sentence: `I love you`
- Target sentence: `Mai tumse pyaar karta hu`

### Step 1: Encoder Processing

- The source sentence is passed to the encoder.
- The encoder generates contextual representations for every source token.
- These representations are passed to the decoder through Cross-Attention.

Example:

`Encoder Output = [H1, H2, H3]`

Shape: `(1, source_seq_len, d_model)`

### Step 2: Initial Decoder Input

- Initially, the decoder receives only the SOS (Start of Sequence) token.
- The token passes through Embedding and Positional Encoding.
- The decoder processes it through:
  1. Masked Self-Attention
  2. Cross-Attention
  3. Feed Forward Network

The decoder generates one output vector:

`H_SOS`

Shape: `(1, 512)`

This vector is passed through the Final Linear Layer and Softmax to predict the first target token.

Prediction: `Mai`

### Step 3: Append the Predicted Token

- The predicted token `Mai` is appended to the previous decoder input.
- The new decoder input becomes:

`[SOS, Mai]`

- Both tokens are passed together through Embedding and Positional Encoding.

Shape: `(1, 2, 512)`

The decoder processes both positions and generates two output vectors:

- `H_SOS`
- `H_Mai`

**Important:** Only the last position output (`H_Mai`) is passed to the Final Linear Layer to predict the next token.

Prediction: `tumse`

### Step 4: Repeat the Process

The predicted token is appended to the decoder input.

New input:

`[SOS, Mai, tumse]`

The decoder processes all three tokens and generates three output vectors:

- `H_SOS`
- `H_Mai`
- `H_tumse`

Only `H_tumse` is passed to the Final Linear Layer and Softmax.

Prediction: `pyaar`

### Step 5: Continue Until EOS

The process continues autoregressively:

| Decoder Input | Last Output Used | Prediction |
|---|---|---|
| `[SOS]` | `H_SOS` | Mai |
| `[SOS, Mai]` | `H_Mai` | tumse |
| `[SOS, Mai, tumse]` | `H_tumse` | pyaar |
| `[SOS, Mai, tumse, pyaar]` | `H_pyaar` | karta |
| `[SOS, Mai, tumse, pyaar, karta]` | `H_karta` | hu |

Once the model predicts the EOS (End of Sequence) token, generation stops.

## 3. Important Concepts

### A. Decoder Input

At every inference step, the decoder receives all previously generated tokens along with SOS.

### B. Masked Self-Attention

- Allows each target position to attend only to previous and current positions.
- Prevents access to future tokens.
- Since future tokens are not available during autoregressive inference, causal masking is mathematically redundant when processing only the generated prefix. Implementations may still retain the causal mask.

### C. Cross-Attention

- Query (Q) comes from decoder representations.
- Key (K) and Value (V) come from encoder outputs.
- Each decoder position generates its own attention output.

### D. Final Linear Layer and Softmax

- The decoder generates one output vector per input position.
- The Final Linear Layer projects each vector into vocabulary-sized logits.
- Softmax converts logits into probabilities.
- During autoregressive inference, only the last position's logits are used to select the next token.

## 4. Tensor Dimensions Example

Assume:

- Batch size = 1
- `d_model = 512`
- Vocabulary size = 10,000

| Decoder Input | Embedding Shape | Decoder Output Shape |
|---|---|---|
| `[SOS]` | `(1, 1, 512)` | `(1, 1, 512)` |
| `[SOS, Mai]` | `(1, 2, 512)` | `(1, 2, 512)` |
| `[SOS, Mai, tumse]` | `(1, 3, 512)` | `(1, 3, 512)` |

For next-token prediction, only the last decoder output vector is selected:

`decoder_output[:, -1, :]`

Its shape is `(1, 512)`.

After the Final Linear Layer:

`(1, 512) → (1, 10000)`

This produces probabilities over the target vocabulary after Softmax.

## 5. KV Cache

In a straightforward implementation, the entire generated sequence is processed again at every inference step.

Efficient implementations use KV Cache:

- Previously calculated Key and Value vectors are stored.
- They are reused at subsequent decoding steps.
- This avoids repeatedly calculating attention information for all previous tokens.

## 6. Training vs Inference

| Training | Inference |
|---|---|
| Ground-truth previous tokens are provided using teacher forcing. | Previously generated tokens are provided. |
| All target positions can be processed in parallel. | Tokens are generated one at a time. |
| Loss is calculated for all valid target positions. | Only the last position's prediction is used for the next token. |
| Causal masking prevents future-token leakage. | Future tokens are not yet available. |

**Key Takeaway:** During inference, the decoder processes the complete generated prefix, but only the last position's output vector is passed to the Final Linear Layer and Softmax to predict the next token.