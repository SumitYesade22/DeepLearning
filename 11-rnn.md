# Recurrent Neural Networks (RNN)

## 1. Why Do We Need RNNs?

Traditional Artificial Neural Networks (ANNs), especially Feedforward Neural Networks (FNNs), process inputs without maintaining an internal state from previous inputs.

They work well for independent data points, but sequential data introduces additional challenges.

### 1.1 What Is Sequential Data?

Sequential data is data where the order of elements matters.

Examples:
- Text: Words in a sentence.
- Speech: Audio signals over time.
- Time series: Stock prices, temperature readings.
- Video: Consecutive frames.
- Sensor data: Heart rate measurements.

Example:

Sentence: `I love machine learning`

The meaning depends on the order of words.

Changing the order:

`Learning love machine I`

produces a different sequence.

Therefore, a model should understand not only individual elements but also their order and context.

### 1.2 Problems with Traditional ANN

**Problem 1: Fixed Input Dimensions**

A traditional ANN expects a fixed number of input features.

Consider two sentences:

- Sentence A: `I love Python` → 3 words.
- Sentence B: `I love machine learning` → 4 words.

If each word is represented by a vector of 100 features:

- Sentence A has 3 × 100 = 300 values.
- Sentence B has 4 × 100 = 400 values.

A standard ANN expects a fixed input dimension, so these sequences cannot directly be passed through the same input layer if represented by simple concatenation.

**Problem 2: Padding**

One solution is to make all sequences the same length using padding.

Example:

Original sequences:

```text
Sentence A: I love Python
Sentence B: I love machine learning
```

After padding:

```text
Sentence A: I love Python <PAD>
Sentence B: I love machine learning
```

Now both sequences have four positions.

However, padding introduces additional positions that do not contain meaningful information.

If padding is not handled correctly, the model may process these artificial positions as ordinary inputs.

Padding also increases computation. Masking can prevent padded positions from contributing to the loss and, in supported recurrent implementations, can prevent them from updating the recurrent state.

Important: Padding is not inherently wrong. It is a standard technique for batching variable-length sequences.

**Problem 3: No Natural Sequential Memory**

A traditional feedforward ANN does not maintain a recurrent hidden state between consecutive time steps.

For example, consider:

`The movie was not good`

The word `not` changes the meaning of `good`.

A model that processes each word without preserving contextual information may struggle to understand this relationship.

An ANN can learn some sequence relationships if the entire sequence is represented appropriately, but it does not have the natural recurrent memory mechanism of an RNN.

### 1.3 How RNN Solves These Problems

A Recurrent Neural Network processes a sequence one time step at a time.

Instead of passing the entire sequence as one fixed-size input, it processes individual elements sequentially.

At every time step, it:
1. Receives the current input.
2. Receives information from the previous hidden state.
3. Updates its hidden state.
4. Optionally generates an output.

The hidden state carries information from previous time steps.

Therefore, an RNN can process sequences of different lengths using the same recurrent parameters.

---

## 2. RNN Architecture

A basic RNN consists of:

1. Input layer
2. Hidden layer (recurrent layer)
3. Output layer

The most important component is the hidden state.

### 2.1 Understanding Hidden State

The hidden state is a vector that stores a learned representation of information from the sequence processed so far.

Example:

Sentence:

`I love machine learning`

The RNN processes the words one at a time.

| Time step | Input | Hidden state |
|---|---|---|
| t1 | I | h1 |
| t2 | love | h2 |
| t3 | machine | h3 |
| t4 | learning | h4 |

At each time step, the new hidden state depends on:

- Current input
- Previous hidden state

Therefore:

h1 = information learned from "I"

h2 = information learned from "I love"

h3 = information learned from "I love machine"

h4 = information learned from "I love machine learning"

The hidden state does not store the original words exactly. It learns a numerical representation of relevant contextual information.

### 2.2 RNN Architecture Diagram

```text
                  ┌───────────┐
                  │  Output   │
                  │   y1      │
                  └─────▲─────┘
                        │
                        │
x1 ───────────────► [Hidden h1]
                        │
                        │ Previous hidden state
                        ▼
x2 ───────────────► [Hidden h2] ─────► Output y2
                        │
                        │
                        ▼
x3 ───────────────► [Hidden h3] ─────► Output y3
                        │
                        ▼
                       ...
```

The hidden state is passed forward to the next time step.

This feedback connection is what makes the network recurrent.

---

## 3. RNN Forward Propagation

Forward propagation is the process of passing inputs through the network to calculate hidden states and predictions.

### 3.1 Parameters of a Simple RNN

A simple RNN contains the following trainable parameters:

| Parameter | Connection |
|---|---|
| W_xh | Input to hidden |
| W_hh | Previous hidden to current hidden |
| b_h | Hidden layer bias |
| W_hy | Hidden to output |
| b_y | Output layer bias |

Important: The same recurrent weights and biases are reused at every time step.

They are not separately created for each word or time step.

### 3.2 Hidden State Calculation

The hidden state at time t is calculated using:

a_t = W_xh * x_t + W_hh * h_(t-1) + b_h

h_t = tanh(a_t)

Where:

- x_t = Current input
- h_(t-1) = Previous hidden state
- W_xh = Input-to-hidden weights
- W_hh = Recurrent weights
- b_h = Hidden bias
- a_t = Hidden layer pre-activation
- h_t = Current hidden state

Why do we use two weight matrices?

Because the hidden layer receives two sources of information:

1. Current input x_t.
2. Previous hidden state h_(t-1).

These two contributions are combined before applying the activation function.

### 3.3 Why Tanh Activation?

Tanh is commonly used in a vanilla RNN hidden layer.

Its output range is:

-1 to +1

It introduces non-linearity and keeps hidden state values bounded.

Formula:

tanh(x) = (e^x - e^(-x)) / (e^x + e^(-x))

### 3.4 Initial Hidden State

At the beginning of a sequence, there is no previous hidden state.

Therefore, a common initialization is:

h_0 = 0

The first hidden state becomes:

h_1 = tanh(W_xh * x_1 + W_hh * h_0 + b_h)

Since h_0 = 0:

h_1 = tanh(W_xh * x_1 + b_h)

The model then uses h_1 to calculate h_2, h_2 to calculate h_3, and so on.

### 3.5 Output Calculation

After calculating the hidden state, the network can generate an output.

o_t = W_hy * h_t + b_y

y_hat_t = OutputActivation(o_t)

The output activation depends on the task.

| Task | Output activation |
|---|---|
| Binary classification | Sigmoid |
| Multiclass classification | Softmax |
| Regression | Linear |

Not every RNN architecture produces an output at every time step. That depends on the task.

---

## 4. Understanding Forward Propagation with an Example

Consider the sequence:

`I love Python`

Assume each word is represented by a vector.

Let:

x1 = Vector representation of "I"

x2 = Vector representation of "love"

x3 = Vector representation of "Python"

Assume the initial hidden state is zero.

**Time step 1**

Input: x1

h1 = tanh(W_xh * x1 + W_hh * h0 + b_h)

The network processes "I" and generates h1.

**Time step 2**

Input: x2

h2 = tanh(W_xh * x2 + W_hh * h1 + b_h)

The network processes "love" using both the current input and the previous hidden state.

**Time step 3**

Input: x3

h3 = tanh(W_xh * x3 + W_hh * h2 + b_h)

The network processes "Python" using the information carried by h2.

The final hidden state h3 represents a learned summary of the sequence.

For a many-to-one task, this final hidden state can be used to predict the sentiment of the entire sentence.

---

## 5. Parameter Sharing in RNN

One of the most important characteristics of RNNs is parameter sharing across time steps.

Consider a sequence with four time steps.

At every time step, the network uses:

- W_xh
- W_hh
- b_h

The same parameters are reused.

```text
Time 1       Time 2       Time 3       Time 4

W_xh ─────── W_xh ─────── W_xh ─────── W_xh

W_hh ─────── W_hh ─────── W_hh ─────── W_hh
```

These are references to the same trainable parameters, not separate copies.

### Why Parameter Sharing?

1. Fewer trainable parameters.
2. The same learned transformation can process every time step.
3. The network can process sequences of different lengths.
4. It does not need a separate set of weights for each sequence position.

This is one reason RNNs are suitable for sequential data.

---

## 6. Types of RNN Architectures

RNN architectures can be classified according to the number of input and output elements.

### 6.1 One-to-One

One input produces one output.

```text
Input ─────► Model ─────► Output
```

Example:
- Traditional image classification.

This is not a typical sequential RNN use case.

### 6.2 One-to-Many

One input produces a sequence of outputs.

```text
             ┌────► Output 1
Input ─► RNN ├────► Output 2
             └────► Output 3
```

Example:
- Image caption generation.
- Music generation conditioned on an initial input.

### 6.3 Many-to-One

A sequence of inputs produces a single output.

```text
Input 1 ──┐
Input 2 ──┼──► RNN ───► Single Output
Input 3 ──┘
```

Example:
- Sentiment analysis.
- Spam classification.
- Sequence classification.

For sentiment analysis:

`The movie was absolutely amazing`

The RNN reads all words and uses the final hidden representation to predict positive or negative sentiment.

### 6.4 Many-to-Many (Aligned)

A sequence of inputs produces a sequence of outputs, with an output corresponding to each input time step.

```text
Input 1 ─────► Output 1
Input 2 ─────► Output 2
Input 3 ─────► Output 3
```

Example:
- Part-of-speech tagging.
- Named Entity Recognition.
- Sequence labelling.

For NER:

```text
Input:   Sumit    lives    in    Mumbai

Output:  PERSON   O        O     LOCATION
```

Each input token receives a corresponding output label.

### 6.5 Many-to-Many (Encoder-Decoder)

The input and output sequences can have different lengths.

```text
Input Sequence
      │
      ▼
   Encoder
      │
      ▼
 Context Representation
      │
      ▼
   Decoder
      │
      ▼
Output Sequence
```

Example:
- Machine translation.
- Sequence-to-sequence text generation.

For example:

Input: "How are you?"

Output: "Comment allez-vous?"

The number of input and output tokens does not need to match.

---

## 7. Types of Recurrent Neural Networks

### 7.1 Vanilla RNN / Simple RNN

The basic recurrent architecture discussed above.

It uses:

h_t = tanh(W_xh * x_t + W_hh * h_(t-1) + b_h)

Advantages:
- Simple architecture.
- Fewer parameters than more complex gated RNNs.
- Suitable for understanding sequential modelling.

Limitations:
- Vanishing gradient problem.
- Exploding gradient problem.
- Difficulty learning long-term dependencies.

### 7.2 LSTM (Long Short-Term Memory)

LSTM is a specialized RNN architecture designed to handle long-term dependencies more effectively.

It introduces:
- Cell state.
- Forget gate.
- Input gate.
- Output gate.

These gates regulate which information should be:
- Forgotten.
- Stored.
- Exposed as output.

The cell state provides a more controlled path for information and gradients through time.

### 7.3 GRU (Gated Recurrent Unit)

GRU is another gated RNN architecture.

It uses:
- Update gate.
- Reset gate.

GRU combines the cell state and hidden state into a single state representation.

Compared with standard LSTM, it has a simpler gating structure and often fewer parameters.

### Comparison

| Feature | Vanilla RNN | LSTM | GRU |
|---|---|---|---|
| Hidden state | Yes | Yes | Yes |
| Separate cell state | No | Yes | No |
| Gates | No | 3 main gates | 2 main gates |
| Long-term dependencies | Difficult | Better | Better |
| Architecture | Simple | More complex | Less complex than LSTM |

---

## 8. Backpropagation in RNN

The training process of an RNN involves:

1. Forward propagation.
2. Loss calculation.
3. Backward propagation.
4. Parameter updates.

However, RNNs have a special backward propagation method called:

**Backpropagation Through Time (BPTT).**

### 8.1 Why Normal Backpropagation Is Not Enough?

In a traditional feedforward network, information flows through layers.

During backpropagation, gradients flow in the reverse direction through those layers.

In an RNN, the hidden state at one time step influences the next hidden state.

For example:

h1 → h2 → h3 → h4

The hidden state h1 can influence not only the output at time step 1, but also later outputs through h2, h3 and h4.

Therefore, when calculating the gradient for an earlier time step, we must account for its influence on future time steps.

This is why RNN backpropagation must move backward through time.

### 8.2 Unrolling the RNN

An RNN is recurrent, meaning it reuses the same hidden layer at every time step.

For calculating gradients, we conceptually expand or unroll the RNN across all time steps.

Original representation:

```text
       ┌─────────────┐
x_t ──►│  RNN Cell   │────► h_t
       └──────▲──────┘
              │
              └── h_(t-1)
```

Unrolled representation:

```text
        Time 1       Time 2       Time 3       Time 4

x1 ───► [RNN] ───► [RNN] ───► [RNN] ───► [RNN]
          │           │           │           │
          ▼           ▼           ▼           ▼
         h1          h2          h3          h4
```

Important:

- Each unrolled cell represents one time step.
- All cells share the same weights.
- The unrolled network behaves like a deep feedforward computation graph for that sequence.
- A sequence of length T creates T recurrent computation steps.

### 8.3 Forward Pass During BPTT

Consider a sequence of three inputs.

```text
x1 ──► h1 ──► y1
        │
        ▼
x2 ──► h2 ──► y2
        │
        ▼
x3 ──► h3 ──► y3
```

During forward propagation:

1. Calculate h1 using x1 and h0.
2. Calculate h2 using x2 and h1.
3. Calculate h3 using x3 and h2.
4. Calculate predictions.
5. Calculate loss.

If outputs are generated at every time step:

L = L1 + L2 + L3

Where:

- L1 = Loss at time step 1.
- L2 = Loss at time step 2.
- L3 = Loss at time step 3.

For a task that only produces a final output, the loss may instead be calculated only from the final prediction.

### 8.4 Backward Pass During BPTT

Now gradients travel backward:

```text
x1 ──► h1 ──► h2 ──► h3
        ◄─────◄─────◄
       Backward gradient flow
```

The backward pass starts from the final time step and moves towards the first time step.

At h3:
- Calculate the error contribution from the output at time step 3.

At h2:
- Consider its contribution to the output at time step 2.
- Also consider its influence on h3 and therefore future losses.

At h1:
- Consider its contribution to the output at time step 1.
- Also consider its influence on h2 and all subsequent losses.

This is the key difference from treating each time step as an independent example.

### 8.5 Why Do Gradients Need to Travel Through Time?

Consider:

h1 → h2 → h3

Suppose the prediction at time step 3 is wrong.

The error may be caused partly by information introduced at time step 1.

For example:

`The movie was not good`

The word "not" appears earlier than "good".

If the model predicts sentiment using the final hidden state, the earlier word must influence the later prediction.

BPTT calculates how the final loss depends on earlier hidden states and shared parameters.

---

## 9. Mathematical Understanding of BPTT

Recall the hidden state equation:

a_t = W_xh * x_t + W_hh * h_(t-1) + b_h

h_t = tanh(a_t)

Output:

o_t = W_hy * h_t + b_y

### 9.1 Chain Rule Across Time

Consider the influence of h1 on h3:

h1 → h2 → h3

Using the chain rule:

∂h3/∂h1 = (∂h3/∂h2) * (∂h2/∂h1)

For a longer sequence:

∂hT/∂h1 = (∂hT/∂h(T-1)) * ... * (∂h2/∂h1)

The gradient passes through multiple recurrent transitions.

Each transition contributes a Jacobian involving:
- Recurrent weight matrix W_hh.
- Derivative of the hidden activation function.

For tanh:

tanh'(a_t) = 1 - tanh(a_t)^2

Since tanh outputs values between -1 and +1, its derivative is between 0 and 1.

Repeated multiplication can make gradients very small.

### 9.2 How Gradients Are Accumulated

The same weights are used at every time step.

Therefore, each time step contributes to the gradient of the same shared parameter.

For input-to-hidden weights:

dL/dW_xh = Σ (delta_t * x_t^T)

For recurrent weights:

dL/dW_hh = Σ (delta_t * h_(t-1)^T)

For hidden bias:

dL/db_h = Σ delta_t

The summation is across the sequence's time steps.

This is important because the same W_xh, W_hh and b_h are reused throughout the sequence.

### 9.3 Hidden Error at Each Time Step

For a simple RNN with losses at every time step, the hidden pre-activation error can be expressed recursively:

delta_t = (W_hy^T * output_error_t + W_hh^T * delta_(t+1)) ⊙ tanh'(a_t)

Where:

- output_error_t = Error contribution from the output at time t.
- delta_(t+1) = Future recurrent error.
- W_hy = Hidden-to-output weights.
- W_hh = Recurrent weights.
- ⊙ = Element-wise multiplication.

At the final time step, there is no future recurrent error, so delta_(T+1) = 0.

This equation captures the key idea of BPTT: the hidden layer receives both current output error and error propagated backward from future time steps.

---

## 10. Vanishing Gradient Problem

Vanishing gradients occur when gradients become extremely small while propagating backward through many time steps.

### Why Does It Happen?

During BPTT, gradients repeatedly multiply by recurrent weight matrices and activation derivatives.

If these multiplications repeatedly reduce gradient magnitude, the gradient becomes progressively smaller.

Example:

0.5 × 0.5 × 0.5 × 0.5 × 0.5 = 0.03125

As the number of time steps increases, the gradient may approach zero.

### Consequences

- Earlier time steps receive very small gradients.
- Earlier inputs have little influence on learning through distant future losses.
- The network struggles to learn long-term dependencies.

Example:

In a long paragraph, an important word at the beginning may be relevant to a prediction at the end.

A vanilla RNN may struggle to preserve and learn this long-distance relationship.

---

## 11. Exploding Gradient Problem

Exploding gradients occur when gradients become excessively large during backpropagation.

Example:

2 × 2 × 2 × 2 × 2 = 32

As the number of time steps increases, the gradient can grow rapidly.

### Consequences

- Very large parameter updates.
- Unstable training.
- Loss may fluctuate or become NaN.
- Model training may fail to converge.

### Solution: Gradient Clipping

Gradient clipping limits the magnitude of gradients before the optimizer updates the parameters.

For example, if the gradient norm exceeds a predefined threshold, the gradient is rescaled.

This helps control exploding gradients.

Important: Gradient clipping does not solve vanishing gradients.

---

## 12. How LSTM and GRU Help

Vanilla RNNs struggle with long-term dependencies because information and gradients must travel through repeated recurrent transformations.

LSTM and GRU introduce gates that control information flow.

### LSTM

- Forget gate controls what information to discard.
- Input gate controls what new information to store.
- Output gate controls what information to expose.
- Cell state provides a more direct path for information and gradient flow.

### GRU

- Update gate controls how much previous information to retain versus new information to incorporate.
- Reset gate controls how much previous information to use when computing the candidate state.

These architectures improve the ability to learn longer dependencies, although they do not guarantee perfect memory over arbitrarily long sequences.


### Why Vanilla RNN Struggles with Long-Term Dependencies?

Vanilla RNNs struggle to learn relationships between inputs that are far apart in a sequence because of the **Vanishing Gradient Problem**.

**Why does this happen?**

1. During BPTT, gradients propagate backward through multiple time steps.
2. At every time step, gradients are multiplied by recurrent weight matrices and activation derivatives.
3. If these repeated multiplications reduce the gradient magnitude, it becomes extremely small.
4. Consequently, earlier time steps receive very weak learning signals.
5. The model struggles to learn how earlier inputs influence distant future outputs.

**Example:**

`The movie was NOT good`

The word `NOT` is important for predicting the sentiment at the end. If its time step receives a very small gradient, the model struggles to learn the relationship between `NOT` and the final prediction.

**Important Distinction:**

- Vanishing Gradient: Learning signal becomes extremely small during backpropagation.
- Long-Term Dependency Problem: The model struggles to learn relationships between distant time steps.

Vanishing gradients do not necessarily mean that information disappears during forward propagation. They primarily make it difficult for the model to learn long-term dependencies.