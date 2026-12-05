# Masked Self-Attention in Transformer Decoder

## 1. Why Do We Need Masked Self-Attention?

To understand Masked Self-Attention, first understand how a traditional RNN/LSTM Decoder works during training.

### Traditional RNN/LSTM Decoder with Teacher Forcing

During training, we use **Teacher Forcing**, where the actual ground-truth token from the previous time step is provided as input instead of the model's predicted token.

Example:

Target Sentence:

```text
I love you
```

The decoder processes:

| Time Step | Input | Expected Output |
|---|---|---|
| 1 | `<BOS>` | I |
| 2 | I | love |
| 3 | love | you |
| 4 | you | `<EOS>` |

**Why do we use Teacher Forcing?**

It prevents prediction errors at one time step from unnecessarily affecting the inputs of subsequent training steps.

However, RNN/LSTM has a sequential dependency between hidden states:

```text
h1 → h2 → h3 → h4
```

The computation of the next hidden state depends on the previous hidden state.

Therefore, even with Teacher Forcing, the decoder's time-step computations remain sequential.

---

## 2. How Does Transformer Enable Parallel Training?

Unlike RNNs/LSTMs, Transformers do not have recurrent hidden-state dependencies.

They use Self-Attention and matrix operations to process the entire sequence in parallel.

### Shifted Right

During Transformer Decoder training, the complete target sequence is shifted right by one position.

Example:

Original Target:

```text
I      love      you      <EOS>
```

Decoder Input:

```text
<BOS>   I        love      you
```

Expected Output:

```text
I       love     you      <EOS>
```

The decoder receives the complete shifted target sequence at once.

Every position is responsible for predicting its corresponding next token.

### Why do we shift the target sequence?

Shifting aligns the decoder input with the next-token prediction objective.

For example:

- `<BOS>` predicts `I`.
- `I` predicts `love`.
- `love` predicts `you`.
- `you` predicts `<EOS>`.

This allows all training positions and their targets to be available together.

### Parallel Computation

The Transformer can calculate Q, K and V for all positions simultaneously.

Attention scores are calculated using matrix multiplication:

```text
Attention Scores = Q × Kᵀ
```

Therefore, unlike RNN/LSTM, the Transformer does not need to wait for the previous position's hidden state before computing the current position.

**Important:** Teacher Forcing alone does not provide parallelization. The parallel computation is possible because Transformer Self-Attention has no recurrent dependency between positions.

---

## 3. Problem: Future Information Leakage

Consider the shifted decoder input:

```text
<BOS>    I    love    you
```

In normal Self-Attention, every Query can attend to all Keys in the sequence.

Therefore:

- Position 1 can attend to all positions.
- Position 2 can attend to all positions.
- Position 3 can attend to all positions.
- Position 4 can attend to all positions.

### Why is this a problem?

Suppose position 2 receives the token `I` and is responsible for predicting `love`.

If normal Self-Attention is used, position 2 can also attend to the future positions containing `love` and `you`.

This allows the model to access future target information before making its prediction.

This is called **Future Information Leakage**.

The model would effectively cheat by looking at future tokens.

To prevent this, we use Masked Self-Attention.

---
![alt text](../images/masked-attention.png)
## 4. What Is Masked Self-Attention?

Masked Self-Attention is a modified form of Self-Attention in which future positions are prevented from contributing to the current position's representation.

It follows a causal restriction:

**A token can attend only to previous tokens and itself, never to future tokens.**

Example:

```text
Input:

<BOS>    I    love    you
```

Causal Attention Mask:

```text
          BOS    I    love    you

BOS        1     0      0      0
I          1     1      0      0
love       1     1      1      0
you        1     1      1      1
```

Where:

- 1 = Attention allowed
- 0 = Attention blocked

Explanation:

- BOS can attend only to BOS.
- I can attend to BOS and I.
- love can attend to BOS, I and love.
- you can attend to BOS, I, love and you.

Thus, every position can access only past and current information.

---

## 5. How Is Masking Implemented?

Normal Scaled Dot-Product Attention:

```text
Attention(Q,K,V) = Softmax(QKᵀ / √d_k) × V
```

In Masked Self-Attention, we add a mask matrix before applying Softmax.

```text
Masked Attention(Q,K,V) =
Softmax((QKᵀ / √d_k) + Mask) × V
```

### Step 1: Calculate Attention Scores

Suppose the attention score matrix is:

```text
          BOS    I    love    you

BOS        2     1      3      4
I          1     3      2      5
love       2     1      4      3
you        1     2      3      4
```

### Step 2: Add the Mask Matrix

The mask matrix contains:

- 0 for allowed positions.
- -∞ for future positions.

```text
          BOS    I    love    you

BOS        0    -∞     -∞     -∞
I          0     0     -∞     -∞
love       0     0      0     -∞
you        0     0      0      0
```

After adding the mask:

```text
          BOS    I    love    you

BOS        2    -∞     -∞     -∞
I          1     3     -∞     -∞
love       2     1      4     -∞
you        1     2      3      4
```

All future attention scores become negative infinity.

### Step 3: Apply Softmax

Recall:

```text
Softmax(x_i) = exp(x_i) / Σ exp(x_j)
```

Important mathematical property:

```text
exp(-∞) = 0
```

Therefore, after applying Softmax:

```text
Softmax(-∞) = 0
```

For example:

```text
Before Softmax:

[2, -∞, -∞, -∞]

After Softmax:

[1, 0, 0, 0]
```

Another example:

```text
Before Softmax:

[1, 3, -∞, -∞]

After Softmax:

[0.119, 0.881, 0, 0]
```

Thus, future positions receive zero attention probability.

### Step 4: Multiply Attention Weights with V

Finally:

```text
Attention Output = Attention Weights × V
```

Since future positions have zero attention weights, their Value vectors do not contribute to the current position's output.

**This is how Masked Self-Attention prevents future information leakage.**

---

## 6. How Does It Enable Parallelization?

This is the key difference between RNN/LSTM and Transformer Decoder training.

### RNN/LSTM Decoder

```text
Time Step 1
     ↓
Time Step 2
     ↓
Time Step 3
     ↓
Time Step 4
```

Each hidden state depends on the previous hidden state.

Therefore, time-step computations are sequential.

### Transformer Decoder

```text
<BOS>     I      love      you
   ↓      ↓        ↓        ↓
  QKV     QKV      QKV      QKV
   ↓      ↓        ↓        ↓
       Matrix Multiplication
                ↓
          Causal Mask
                ↓
             Softmax
                ↓
              × V
                ↓
       All Position Outputs
```

All positions can be processed together using matrix operations.

The causal mask ensures that parallel computation does not expose future information.

### Important Distinction

| Concept | Purpose |
|---|---|
| Teacher Forcing | Provides actual previous target tokens during training |
| Shifted Right | Aligns decoder inputs with next-token targets |
| Self-Attention | Enables parallel computation across positions |
| Causal Mask | Prevents access to future tokens |

---

## 7. Training vs Inference

### During Training

- The complete ground-truth target sequence is available.
- The target sequence is shifted right.
- All positions are processed in parallel.
- Causal masking prevents future information leakage.
- Loss can be calculated for all target positions together.

### During Inference

The actual target sentence is not available.

The decoder generates tokens autoregressively.

Example:

```text
Step 1:

Input: <BOS>
Output: I

Step 2:

Input: <BOS> I
Output: love

Step 3:

Input: <BOS> I love
Output: you
```

The next token depends on previously generated tokens.

Therefore, autoregressive generation remains sequential.
