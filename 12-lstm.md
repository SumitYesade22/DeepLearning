# Long Short-Term Memory (LSTM)

## 1. What is LSTM?

LSTM (Long Short-Term Memory) is a special type of Recurrent Neural Network (RNN) designed to learn long-term dependencies in sequential data.

Vanilla RNN struggles with long-term dependencies mainly because of the vanishing gradient problem.

During Backpropagation Through Time (BPTT), gradients can become extremely small as they propagate through multiple time steps.

Consequently:
- Earlier time steps receive very weak learning signals.
- The model struggles to learn relationships between distant inputs and future outputs.
- Important information from earlier parts of a sequence may not be effectively retained or used.

**How LSTM helps:**

LSTM introduces:
- A separate Cell State (long-term information pathway).
- A Hidden State (current output representation).
- Three gates that control information flow.

These mechanisms help preserve important information and improve gradient propagation through time.

---

## 2. LSTM Architecture

LSTM maintains two states:

| State | Purpose |
|---|---|
| Cell State (C_t) | Carries long-term information across time steps |
| Hidden State (h_t) | Represents current information and produces output |

At every time step, LSTM receives:

- Current input: x_t
- Previous hidden state: h_(t-1)
- Previous cell state: C_(t-1)

It produces:

- Updated cell state: C_t
- Updated hidden state: h_t

### LSTM Architecture Diagram

<!-- Add your cleaned LSTM architecture image below -->

![LSTM Architecture](images/lstm.png)

---

## 3. Why Does LSTM Need Gates?

The main purpose of gates is to control the flow of information.

LSTM uses three gates:

1. Forget Gate
2. Input Gate
3. Output Gate

All three gates use the current input and previous hidden state to calculate their values.

Combined input:

`[h_(t-1), x_t]`

Here, `[ ]` represents concatenation.

The sigmoid activation function is used in gates because its output lies between 0 and 1.

- 0 = Block information.
- 1 = Allow information.
- Values between 0 and 1 = Partially allow information.

These gate values are vectors, so different components of the state can be controlled independently.

---

## 4. Forget Gate

The Forget Gate decides how much information from the previous cell state should be retained or forgotten.

Formula:

`f_t = sigmoid(W_f * [h_(t-1), x_t] + b_f)`

Where:

- W_f = Forget gate weights.
- b_f = Forget gate bias.
- h_(t-1) = Previous hidden state.
- x_t = Current input.
- f_t = Forget gate output.

The previous cell state is multiplied element-wise by the forget gate:

`f_t * C_(t-1)`

Example:

If a forget gate component outputs:

- 0 → Completely forget that component.
- 1 → Completely retain that component.
- 0.8 → Retain 80% of that component.

**Purpose:** Remove irrelevant information from previous memory while preserving useful information.

---

## 5. Input Gate

The Input Gate decides how much new information should be added to the cell state.

It involves two calculations.

### A. Input Gate Activation

`i_t = sigmoid(W_i * [h_(t-1), x_t] + b_i)`

It determines how much candidate information should be added.

### B. Candidate Cell State

`C_candidate = tanh(W_c * [h_(t-1), x_t] + b_c)`

It generates new candidate information using the current input and previous hidden state.

Why tanh?

- Produces values between -1 and +1.
- Allows candidate information to have positive or negative values.
- Introduces non-linearity.

### Important Distinction

`C_candidate` is not the final cell state.

It represents potential new information that may be added to the existing memory.

The input gate controls how much of this candidate information is accepted.

Selected new information:

`i_t * C_candidate`

---

## 6. Cell State Update

This is the most important equation in LSTM.

`C_t = f_t * C_(t-1) + i_t * C_candidate`

The updated cell state has two contributions:

**1. Retained previous information**

`f_t * C_(t-1)`

The forget gate controls how much previous memory is retained.

**2. Selected new information**

`i_t * C_candidate`

The input gate controls how much candidate information is added.

These two contributions are added to generate the updated cell state.

### Important Distinction

| Term | Meaning |
|---|---|
| C_(t-1) | Previous cell state |
| C_candidate | Newly generated candidate information |
| C_t | Final updated cell state |

C_candidate and C_t are not the same thing.

C_candidate is generated from the previous hidden state and current input.

C_t is calculated by combining retained previous memory with selected new information.

**Key idea:** LSTM does not completely replace its previous memory at every time step. It can preserve useful information and selectively update it.

---

## 7. Output Gate

The Output Gate decides how much information from the updated cell state should be exposed as the current hidden state.

First, calculate the output gate:

`o_t = sigmoid(W_o * [h_(t-1), x_t] + b_o)`

Then calculate the hidden state:

`h_t = o_t * tanh(C_t)`

Here:

- o_t = Output gate activation.
- C_t = Updated cell state.
- h_t = Current hidden state.

The tanh transforms the cell state into a bounded representation.

The output gate controls which parts of this representation are exposed.

**Purpose:** Generate the current hidden representation using selected information from the cell state.

---

## 8. Complete LSTM Forward Propagation

At each time step, LSTM performs the following operations:

**Step 1: Receive inputs**

- Current input: x_t
- Previous hidden state: h_(t-1)
- Previous cell state: C_(t-1)

**Step 2: Calculate Forget Gate**

`f_t = sigmoid(W_f * [h_(t-1), x_t] + b_f)`

Decides what previous information to retain.

**Step 3: Calculate Input Gate**

`i_t = sigmoid(W_i * [h_(t-1), x_t] + b_i)`

Decides how much new information to add.

**Step 4: Generate Candidate Cell State**

`C_candidate = tanh(W_c * [h_(t-1), x_t] + b_c)`

Generates candidate new information.

**Step 5: Update Cell State**

`C_t = f_t * C_(t-1) + i_t * C_candidate`

Combines retained old information and selected new information.

**Step 6: Calculate Output Gate**

`o_t = sigmoid(W_o * [h_(t-1), x_t] + b_o)`

Controls information exposed from the cell state.

**Step 7: Calculate Hidden State**

`h_t = o_t * tanh(C_t)`

Produces the current hidden representation.

The updated C_t and h_t are passed to the next time step.

---

## 9. How Does LSTM Overcome the Vanishing Gradient Problem?

This is one of the most important advantages of LSTM.

### Problem in Vanilla RNN

In vanilla RNN, hidden states are repeatedly transformed:

`h_1 -> h_2 -> h_3 -> ... -> h_t`

During BPTT, gradients pass through multiple recurrent transformations and activation derivatives.

Repeated multiplication can make gradients extremely small.

As a result, earlier time steps receive weak learning signals, making long-term dependencies difficult to learn.

### LSTM Solution: Additive Cell State Update

Recall the cell state equation:

`C_t = f_t * C_(t-1) + i_t * C_candidate`

Unlike a standard RNN's repeated hidden-state transformation, LSTM provides a relatively direct additive pathway through the cell state.

Consider the simplified case where the forget gate is close to 1 and gate interactions are temporarily treated as fixed:

`C_t ≈ C_(t-1) + i_t * C_candidate`

Then:

`dC_t / dC_(t-1) ≈ 1`

More generally, along the direct cell-state path, the derivative is controlled by the forget gate:

`dC_t / dC_(t-1) ≈ f_t`

If the forget gate remains close to 1, gradients can propagate through many time steps without shrinking rapidly along this pathway.

### Benefits

- Helps preserve important information over longer sequences.
- Provides a more direct gradient pathway.
- Reduces the severity of vanishing gradients.
- Improves learning of long-term dependencies.

**Important:** LSTM does not completely eliminate vanishing gradients. It makes gradient flow easier to preserve through its cell-state pathway.

---

## 10. LSTM vs Vanilla RNN

| Feature | Vanilla RNN | LSTM |
|---|---|---|
| Hidden State | Yes | Yes |
| Separate Cell State | No | Yes |
| Gates | No | Forget, Input, Output |
| Memory Control | Limited | Gate-controlled |
| Long-term Dependencies | Difficult to learn | Better ability to learn |
| Vanishing Gradient | More susceptible | Reduced severity |
| Complexity | Lower | Higher |
| Parameters | Fewer | More |

