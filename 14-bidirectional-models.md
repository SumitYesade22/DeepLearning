# Bidirectional RNN (BiRNN)

## 1. What is a Bidirectional RNN?

A Bidirectional RNN (BiRNN) is a recurrent neural network architecture that processes a sequence in **two directions**:

1. **Forward Direction:** Processes the sequence from left to right.
2. **Backward Direction:** Processes the sequence from right to left.

Unlike a unidirectional RNN, which uses only past and current information, a BiRNN can use both past and future context to create a representation at each time step.

**Important:** Bidirectional is not a separate type of recurrent cell. It is an architecture that can use Simple RNN, LSTM, or GRU cells.

Examples:
- Bidirectional Simple RNN
- Bidirectional LSTM (BiLSTM)
- Bidirectional GRU (BiGRU)

---

## 2. Why Do We Need Bidirectional RNN?

Consider the sentence:

`I went to the bank to deposit money.`

The word `bank` becomes easier to interpret using the surrounding context.

- Previous context: `I went to the bank`
- Future context: `to deposit money`

A unidirectional RNN processes only left-to-right, so when it reaches `bank`, it has not processed the future words yet.

A Bidirectional RNN processes the sequence in both directions. Therefore, the representation of `bank` can incorporate information from both sides.

**Key idea:** Bidirectional networks capture context from both past and future time steps.

---

## 3. Architecture and Working

Consider the input sequence:

`I love machine learning`

### Forward Pass

Processes the sequence from left to right:

`I → love → machine → learning`

At each time step, the forward network uses:
- Current input
- Previous forward hidden state

### Backward Pass

Processes the sequence from right to left:

`learning → machine → love → I`

At each time step, the backward network uses:
- Current input
- Previous backward hidden state (from the reverse processing direction)

### Combining Outputs

At each original time step, the forward and backward hidden outputs are combined.

With concatenation:

`h_t = [h_forward_t ; h_backward_t]`

For example:

| Word | Forward output | Backward output | Combined output |
|---|---|---|---|
| I | F1 | B1 | [F1, B1] |
| love | F2 | B2 | [F2, B2] |
| machine | F3 | B3 | [F3, B3] |
| learning | F4 | B4 | [F4, B4] |

The combined output contains information from both directions.

**Note:** Concatenation joins two vectors. It does not itself apply an activation function.

---

## 4. Hidden State and Weight Sharing

A Bidirectional RNN contains two separate recurrent networks:

- Forward RNN
- Backward RNN

Each direction has its own weights and hidden states.

### Within Each Direction

Weights are shared across all time steps.

For example, the forward network uses the same recurrent weights while processing:

`I → love → machine → learning`

Similarly, the backward network shares its own weights while processing in reverse.

### Between Directions

Forward and backward networks have separate parameters.

They do not share weights with each other.

---

## 5. Bidirectional LSTM (BiLSTM)

A BiLSTM combines two independent LSTMs:

1. Forward LSTM
2. Backward LSTM

Each LSTM maintains its own:
- Hidden state (`h_t`)
- Cell state (`C_t`)
- Forget gate
- Input gate
- Output gate

The forward LSTM captures left-to-right context, while the backward LSTM captures right-to-left context.

Their outputs are combined at each time step.

**Important:** Both directions independently perform normal LSTM operations. Bidirectional architecture does not change the internal LSTM gate equations.

The same concept applies to Bidirectional GRU (BiGRU).

---

## 6. Stacked Bidirectional RNN

Multiple Bidirectional RNN layers can be stacked.

Example:

`Input Sequence → BiLSTM Layer 1 → BiLSTM Layer 2 → Dense Layer`

### How Does It Work?

1. The first BiLSTM processes the input sequence in both directions.
2. At each time step, forward and backward outputs are concatenated.
3. These combined outputs form a new sequence representation.
4. The second BiLSTM receives this entire sequence as its input.
5. The second layer independently processes the new sequence in both directions.

### Important Distinction

There are two different connections:

**Recurrent connection:**
- Forward hidden state connects to the next forward time step.
- Backward hidden state connects to the next backward time step.

**Layer-to-layer connection:**
- The concatenated output of one Bidirectional layer is passed to the next layer.

The concatenated output is NOT fed back as the recurrent hidden state of either direction in the same layer.

---

## 7. return_sequences in Bidirectional RNN

`return_sequences` determines whether the layer returns outputs for every time step or only the final directional outputs.

### return_sequences=True

Returns the combined output at every time step.

Useful for:
- NER
- POS tagging
- Sequence labeling
- Stacking another recurrent layer

### return_sequences=False

Returns one combined vector per input sequence.

Useful for:
- Sentiment classification
- Text classification
- Sequence-level prediction

**Important:** Even when `return_sequences=False`, the network still processes every time step. Only the returned output is different.

---

## 8. Output Shape

Suppose:

- Batch size = 36
- Sequence length = 10
- Embedding dimension = 100
- LSTM units per direction = 64
- Merge mode = Concatenation

### Input Shape

`(36, 10, 100)`

Meaning:
- 36 sequences
- 10 time steps per sequence
- 100 features per time step

### return_sequences=True

Each direction produces 64 features per time step.

After concatenation:

`64 + 64 = 128`

Output shape:

`(36, 10, 128)`

### return_sequences=False

Only one combined vector is returned per sequence.

Output shape:

`(36, 128)`

**Remember:** 36 sequences produce 36 separate output vectors. The batch dimension is not removed.

---

## 9. Merge Modes

Forward and backward outputs can be combined using different merge modes.

Common options:

| Merge Mode | Operation |
|---|---|
| concat | Concatenates both outputs |
| sum | Adds both outputs |
| ave | Takes their average |
| mul | Element-wise multiplication |

Concatenation is commonly used because it retains the features from both directions separately.

---

## 10. Applications

Bidirectional RNNs are useful when the complete input sequence is available before making a prediction.

Common applications:

- Named Entity Recognition (NER)
- Part-of-Speech (POS) tagging
- Sentiment analysis
- Text classification
- Speech recognition
- Sequence labeling
- Offline time-series analysis

### Why Useful for NER?

Consider:

`Apple released a new iPhone.`

To identify `Apple` correctly as an organization, context from both preceding and following words can be useful.

A Bidirectional model can use both directions of context.

---

## 11. Limitations

1. **Higher Computational Cost:** Two recurrent networks are used instead of one.
2. **More Parameters:** Forward and backward networks have separate weights.
3. **Higher Memory Usage:** Both directional networks and their activations must be handled.
4. **Not Suitable for Strict Real-Time Prediction:** Future inputs are unavailable when processing a live sequence.
5. **Long Sequence Processing:** Recurrent computation remains sequential within each direction.

### When Not to Use Bidirectional RNN?

For autoregressive next-token generation:

`The weather today is ____`

The model should predict the next token using only information available so far.

It cannot use future tokens that have not been generated yet.

Therefore, unidirectional architectures are generally more suitable for autoregressive generation.

