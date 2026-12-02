# Attention Mechanism in Seq2Seq

## 1. Why Do We Need Attention?

In a basic Encoder-Decoder architecture:

1. The Encoder processes the complete input sequence.
2. It compresses the input information into its final hidden state and cell state.
3. These final states initialize the Decoder.
4. The Decoder generates the output sequence using this compressed information.

### Problem: Context Bottleneck

The Encoder must represent the entire input sequence using a fixed-size representation.

For short sequences, this may work reasonably well. However, for long sequences, important information from earlier input tokens may not be represented sufficiently in the final states.

This is known as the **Context Bottleneck**.

### Solution: Attention Mechanism

Attention allows the Decoder to access all the Encoder's time-step hidden states instead of relying only on the final Encoder states.

For every output time step, the Decoder can focus on different parts of the input sequence.

For example:

Input: "I love machine learning"

When generating the French translation, the Decoder may focus on different input words at different output steps.

This ability to dynamically focus on relevant input positions is called Attention.

---

## 2. How Attention Works

Suppose the Encoder processes an input sequence of length 4.

It produces:

- h1: Hidden state after processing word 1
- h2: Hidden state after processing word 2
- h3: Hidden state after processing word 3
- h4: Hidden state after processing word 4

These are the Encoder's hidden outputs at each time step.

**Important:** Attention normally uses these hidden states, not the Encoder's cell states.

### Step 1: Calculate Attention Scores

At every Decoder time step, the attention mechanism calculates how relevant each Encoder hidden state is to the current decoding step.

It compares the Decoder hidden state with each Encoder hidden state.

For example, while generating output word 2:

- Compare Decoder state with h1.
- Compare Decoder state with h2.
- Compare Decoder state with h3.
- Compare Decoder state with h4.

This produces attention scores:

e(t,1), e(t,2), e(t,3), e(t,4)

Here:
- t = Current Decoder time step.
- i = Encoder time step.

A higher score indicates greater relevance.

### Step 2: Apply Softmax

Attention scores are passed through Softmax to convert them into normalized attention weights.

alpha(t,i) = exp(e(t,i)) / sum(exp(e(t,j)))

Properties:

- Each attention weight lies between 0 and 1.
- All attention weights for a particular Decoder time step sum to 1.
- Higher attention weight means greater focus on that Encoder position.

For example:

| Encoder hidden state | Attention weight |
|---|---:|
| h1 | 0.10 |
| h2 | 0.60 |
| h3 | 0.20 |
| h4 | 0.10 |

The Decoder is focusing most strongly on h2.

These weights are recalculated at every Decoder time step.

### Step 3: Calculate Context Vector

The context vector is calculated as the weighted sum of all Encoder hidden states.

c(t) = alpha(t,1)*h1 + alpha(t,2)*h2 + ... + alpha(t,n)*hn

For example:

c(t) = 0.10*h1 + 0.60*h2 + 0.20*h3 + 0.10*h4

The context vector is a representation of the input information that is most relevant to the current Decoder step.

**Important:**
- Attention weights are scalars.
- Encoder hidden states are vectors.
- The context vector is also a vector.
- A new context vector is calculated at every Decoder output step.

---

## 3. Bahdanau Attention (Additive Attention)

Bahdanau Attention is also called Additive Attention.

Its main idea is to calculate attention scores using a small neural network.

### Step 1: Calculate Attention Scores

Bahdanau Attention commonly uses:

- Previous Decoder hidden state: s(t-1)
- Encoder hidden state: h(i)

Score calculation:

e(t,i) = v^T * tanh(Ws*s(t-1) + Wh*h(i))

Where:

- s(t-1): Previous Decoder hidden state.
- h(i): Hidden state from Encoder time step i.
- Ws and Wh: Trainable weight matrices.
- v: Trainable weight vector.
- tanh: Non-linear activation function.
- e(t,i): Attention score.

The scoring network calculates a score for every Encoder hidden state.

### Step 2: Calculate Attention Weights

Apply Softmax over all Encoder positions:

alpha(t,i) = Softmax(e(t,i))

### Step 3: Calculate Context Vector

c(t) = sum(alpha(t,i) * h(i))

### Step 4: Pass Context to Decoder LSTM

In the commonly taught Bahdanau implementation, the context vector is combined with the current target token embedding and provided as input to the Decoder LSTM.

Decoder LSTM receives:

- Previous hidden state: s(t-1)
- Previous cell state: C(t-1)
- Previous target token embedding
- Current context vector: c(t)

The Decoder LSTM then calculates its new hidden and cell states.

### Bahdanau Flow

![alt text](images/bahdanau-attention.png)

Previous target token embedding + Context vector
                |
                v
          Decoder LSTM
                |
                v
        New Decoder states
                |
                v
           Output Layer
                |
                v
         Next token prediction

**Key Point:** In the common Bahdanau formulation, context is incorporated into the Decoder LSTM input.

---

## 4. Luong Attention (Multiplicative Attention)

Luong Attention is also called Multiplicative Attention.

Unlike Bahdanau's additive scoring approach, Luong commonly calculates attention scores using dot products or a bilinear transformation.

### Step 1: Calculate Attention Scores

A common Luong score function is:

e(t,i) = s(t)^T * h(i)

Where:

- s(t): Current Decoder hidden state.
- h(i): Encoder hidden state.
- e(t,i): Attention score.

Luong also has other scoring variants:

**Dot:**

e(t,i) = s(t)^T * h(i)

**General:**

e(t,i) = s(t)^T * W * h(i)

**Concat:**

e(t,i) = v^T * tanh(W * [s(t); h(i)])

The General and Concat variants use trainable transformations.

### Step 2: Calculate Attention Weights

Apply Softmax over the Encoder positions:

alpha(t,i) = Softmax(e(t,i))

### Step 3: Calculate Context Vector

c(t) = sum(alpha(t,i) * h(i))

### Step 4: Combine Context with Decoder Hidden State

In the commonly taught Luong formulation, the context vector is combined with the Decoder's current hidden state after the Decoder LSTM has produced it.

For example:

h_combined = tanh(Wc * [c(t); s(t)])

Where:

- c(t): Attention context vector.
- s(t): Current Decoder hidden state.
- Wc: Trainable weight matrix.
- h_combined: Combined representation.

This combined representation is passed to the output layer to predict the next token.

### Luong Flow

![alt text](images/luong.png)

Previous target token embedding
                |
                v
          Decoder LSTM
                |
                v
       Current Decoder hidden state
                |
                v
         Attention Mechanism
                |
                v
          Context vector
                |
                v
    Combine context + hidden state
                |
                v
           Output Layer
                |
                v
         Next token prediction

**Key Point:** In the common Luong formulation, context is combined with the Decoder hidden state after the LSTM, rather than being provided as an input to the LSTM.

---

## 5. Bahdanau vs Luong Attention

| Feature | Bahdanau | Luong |
|---|---|---|
| Other name | Additive Attention | Multiplicative Attention |
| Score calculation | Small neural network | Dot product or transformed dot product |
| Decoder state used for scoring | Previous hidden state s(t-1) | Current hidden state s(t) |
| Context integration | Commonly before Decoder LSTM | Commonly after Decoder LSTM |
| Computation | Generally more computationally involved | Dot-product version is generally simpler |

**Important:** These are the commonly taught formulations. Attention integration can vary across implementations, so the diagram or implementation being studied should always be checked.

---

## 6. Important LSTM State Connections

Even when Attention is used, the Encoder and Decoder still maintain their LSTM states.

### Encoder to Decoder Initialization

For a standard LSTM Encoder-Decoder:

- Encoder final hidden state initializes Decoder hidden state.
- Encoder final cell state initializes Decoder cell state.

h(0) = Encoder final hidden state

C(0) = Encoder final cell state

Attention does not remove this initialization connection.

### What Does Attention Use?

Attention normally uses:

- Encoder hidden outputs at all time steps: h1, h2, ..., hn.
- Decoder hidden state for the current attention calculation.

It does not normally use the Encoder cell states or Decoder cell states directly for attention scoring.

Remember:

- Hidden state and cell state are maintained internally by the LSTM.
- Attention generally works with the hidden-state outputs.

---

## 7. Attention During Training and Inference

The overall training and inference process remains similar to basic Seq2Seq, but attention calculations are added at every Decoder time step.

### During Training

Teacher Forcing is commonly used:

1. Encoder processes the input sequence.
2. Encoder states initialize the Decoder.
3. Decoder receives the actual previous target token.
4. Attention scores are calculated.
5. Context vector is generated.
6. Decoder predicts the next token.
7. Prediction is compared with the actual target token using a loss function.

### During Inference

1. Encoder processes the input sequence.
2. Decoder starts with the SOS token.
3. Attention calculates the context vector.
4. Decoder predicts the next token.
5. The predicted token is fed back as the next Decoder input.
6. This continues until EOS is generated or a maximum output length is reached.

The key difference remains:

- Training: Previous actual target token can be provided.
- Inference: Previous predicted token is provided.

---

## 8. Limitations of Attention

Attention reduces the fixed-size context bottleneck, but it does not solve every problem.

1. **Computational Cost:** Every Decoder step calculates scores against all Encoder positions. For long sequences, this can be expensive.
2. **Memory Usage:** Encoder outputs must be retained for attention calculations.
3. **Sequential Processing:** Traditional RNN-based Encoder and Decoder still process tokens sequentially, limiting parallelization.

Modern Transformer architectures use self-attention to process sequences more efficiently in parallel during training.
