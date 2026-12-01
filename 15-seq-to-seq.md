# Sequence-to-Sequence (Seq2Seq) Learning

## 1. What is Sequence-to-Sequence?

Sequence-to-Sequence (Seq2Seq) is a neural network architecture that takes an input sequence and generates an output sequence.

The input and output sequences may have different lengths.

**Examples:**

- Machine Translation: English → French
- Text Summarization: Long text → Short summary
- Chatbots: User message → Response
- Speech Recognition: Audio → Text
- Text Generation: Input sequence → Generated sequence

Seq2Seq is commonly implemented using an **Encoder-Decoder architecture**.

---
![encoder decoder](images/basic_seqtoseq.png)

## 2. Encoder-Decoder Architecture

A basic Seq2Seq architecture contains two main components:

1. Encoder
2. Decoder

![encoder](images/encoder.png)

### A. Encoder

The Encoder processes the complete input sequence and converts it into an internal representation.

For an LSTM-based Encoder:

- Input tokens are processed one time step at a time.
- At every time step, the LSTM updates its hidden state and cell state.
- After processing the complete sequence, the final hidden state and cell state can be passed to the Decoder.

Example:

`I love machine learning`

The Encoder processes:

`I → love → machine → learning`

Its final states are:

- `h_final`: Final hidden state.
- `C_final`: Final cell state.

### B. Decoder

The Decoder uses the Encoder's information to generate the output sequence.

In an LSTM-based Seq2Seq model, the Encoder's final states are commonly used to initialize the Decoder:

- `h_final` → Initial hidden state of Decoder.
- `C_final` → Initial cell state of Decoder.

The Decoder then generates output tokens one at a time.

Example:

`I love you` → `Je t'aime`

The Decoder generates:

`<SOS> → Je → t'aime → <EOS>`

Where:

- `<SOS>` = Start of Sequence.
- `<EOS>` = End of Sequence.

---

## 3. Role of Hidden State and Cell State

LSTM maintains two different states:

### Hidden State (`h_t`)

- Represents the current contextual output of the LSTM.
- Contains information from the current input and previous context.
- Is passed to the next time step.
- Can also be used by downstream layers.

It is commonly understood as the exposed or short-term contextual representation.

### Cell State (`C_t`)

- Acts as the LSTM's internal memory pathway.
- Carries information across multiple time steps.
- Is updated using the forget gate and input gate.
- Helps preserve useful information over longer sequences.

It is commonly understood as the long-term memory pathway.

**Important:** Short-term and long-term are conceptual descriptions, not strict separation. Both states can contain information from multiple time steps.

### In Seq2Seq

After the Encoder processes the complete input:

- Its final hidden state initializes the Decoder's hidden state.
- Its final cell state initializes the Decoder's cell state.

This allows the Decoder to start generating output using the information encoded from the input sequence.

---

![seqtoseq](images/seqtoseq.png)

## 4. How Does the Decoder Generate Output?

The Decoder generally generates one token at a time.

Consider:

`I love you` → `Je t'aime`

The generation process:

1. The Decoder receives the Encoder's final states.
2. A special `<SOS>` token is provided as the initial input.
3. The Decoder predicts the first output token: `Je`.
4. The predicted token is used as input at the next time step.
5. The Decoder predicts the next token: `t'aime`.
6. The process continues until `<EOS>` is generated.

The same Decoder LSTM is reused across all output time steps. It does not create a separate LSTM layer for every output word.

**Important:** The Decoder generates the output sequence autoregressively, meaning the next token depends on the Decoder's current state and the previous output token.

---

## 5. Training vs Inference

The Decoder behaves differently during training and inference.

### A. Training Phase — Teacher Forcing

During training, the actual previous target token is commonly provided as the next Decoder input.

This technique is called Teacher Forcing.

Example:

Target sequence:

`<SOS> Je t'aime <EOS>`

Training:

| Decoder Input | Expected Output |
|---|---|
| `<SOS>` | Je |
| Je | t'aime |
| t'aime | `<EOS>` |

Even if the Decoder predicts an incorrect token, the next training step can still receive the actual previous target token.

**Why?**

It helps the Decoder learn the correct next-token prediction using the expected previous context.

### B. Inference Phase

During inference, the actual target sequence is unavailable.

Therefore:

1. Decoder receives `<SOS>`.
2. Predicts the first token.
3. Uses its predicted token as the next input.
4. Predicts the following token.
5. Continues until `<EOS>` or a maximum generation length is reached.

**Key Difference:**

- Training: Uses actual previous target tokens (Teacher Forcing).
- Inference: Uses previously generated tokens.

---

## 6. Sequence Length in Seq2Seq

One important property of Seq2Seq is that input and output lengths do not need to match.

Examples:

| Input | Output |
|---|---|
| `I am fine` | `Je vais bien` |
| `How are you doing?` | `Comment ça va?` |
| Long article | Short summary |

This is possible because the Encoder processes the input sequence independently, while the Decoder generates the output sequence step by step.

---

## 7. Types of Seq2Seq Models

Seq2Seq is an architecture, not a specific recurrent cell.

It can be implemented using different neural network components:

- RNN Encoder + RNN Decoder
- LSTM Encoder + LSTM Decoder
- GRU Encoder + GRU Decoder
- Bidirectional LSTM Encoder + LSTM Decoder

The choice depends on the task and architecture requirements.

![stacked](images/stacked-seqtoseq.png)

---

## 8. Limitation of Basic Seq2Seq: Context Bottleneck

In a basic Encoder-Decoder model, the Encoder's final states are used to transfer information about the entire input sequence to the Decoder.

For a short sentence, this may work reasonably well.

However, consider a very long sentence or paragraph.

The Encoder must represent the relevant information from the entire input through a fixed-size set of final state vectors.

### Problems

- Important information from earlier words may become difficult to preserve.
- The Decoder receives a compressed representation of the input.
- Performance can degrade on long sequences.

This limitation is commonly called the **Context Bottleneck**.

---

## 9. Attention Mechanism

Attention was introduced to address the context bottleneck in basic Encoder-Decoder models.

Instead of depending only on the final Encoder states, the Decoder can access information from the Encoder's outputs at multiple input time steps.

### Basic Idea

At each Decoder time step:

1. The Decoder uses its current state to calculate attention scores.
2. Scores determine how relevant each Encoder output is.
3. Scores are converted into attention weights.
4. A weighted combination of Encoder outputs creates a context vector.
5. The Decoder uses this context vector to generate the next output token.

**Key Difference:**

- Basic Seq2Seq: Decoder relies on the fixed final Encoder representation.
- Seq2Seq with Attention: Decoder can dynamically focus on relevant Encoder time steps.

Attention is especially useful for longer input sequences.

---

## 10. Applications of Seq2Seq

| Application | Input | Output |
|---|---|---|
| Machine Translation | English sentence | French sentence |
| Text Summarization | Long article | Short summary |
| Chatbots | User message | Response |
| Speech Recognition | Audio sequence | Text sequence |
| Question Answering | Question/context | Answer sequence |

---
