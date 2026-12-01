# Gated Recurrent Unit (GRU)

## 1. Introduction

GRU (Gated Recurrent Unit) is a type of Recurrent Neural Network (RNN) architecture designed to capture short-term and long-term dependencies in sequential data.

It was introduced as a simpler alternative to LSTM.

Unlike LSTM, GRU:
- Does not maintain a separate Cell State.
- Maintains only one state: Hidden State (`h_t`).
- Uses two gates: Reset Gate and Update Gate.

The Hidden State carries information from previous time steps and gets updated at every new time step.

## 2. GRU Architecture

![GRU Architecture](images/gru.png)

At every time step, GRU receives two inputs:

- Current Input (`x_t`): Current word's embedding or input representation.
- Previous Hidden State (`h_(t-1)`): Accumulated information from previous time steps.

These inputs are processed through gating mechanisms to generate the updated Hidden State (`h_t`).

Unlike LSTM, GRU does not maintain a separate Cell State (`C_t`).

## 3. Gates in GRU

GRU contains two gates:

1. Reset Gate (`r_t`)
2. Update Gate (`z_t`)

### A. Reset Gate (`r_t`)

**Purpose:** Determines how much information from the previous hidden state should be considered while calculating the Candidate Hidden State.

Formula:

`r_t = sigmoid(W_r [h_(t-1), x_t] + b_r)`

Where:
- `h_(t-1)` = Previous Hidden State
- `x_t` = Current Input
- `W_r` = Reset Gate weights
- `b_r` = Reset Gate bias

The Reset Gate produces values between 0 and 1.

- Values closer to 0 suppress past information.
- Values closer to 1 preserve past information.

### B. Filtering Previous Hidden State

After calculating the Reset Gate, its output is multiplied element-wise with the previous hidden state.

`Filtered Past = r_t * h_(t-1)`

Example:

`h_(t-1) = [0.8, 0.6]`

`r_t = [0.2, 0.9]`

After element-wise multiplication:

`Filtered Past = [0.16, 0.54]`

- The first dimension is largely suppressed.
- The second dimension is largely preserved.

**Important:** The original previous hidden state is not deleted or modified. Only a filtered version is used for candidate computation.

### C. Candidate Hidden State (`h̃_t`)

**Purpose:** Generates a proposed new representation using the current input and filtered previous hidden state.

Formula:

`h̃_t = tanh(W_h [r_t * h_(t-1), x_t] + b_h)`

Two inputs are used:

- Filtered Previous Hidden State (`r_t * h_(t-1)`)
- Current Input (`x_t`)

These inputs are concatenated and passed through a weighted transformation followed by the `tanh` activation function.

**What does Candidate Hidden State mean?**

It is a proposed new representation generated using:
- Selected past context (filtered by the Reset Gate).
- Current input information.

It represents what the updated hidden state could look like after considering the current input.

However, it is not the final hidden state.

It is called a candidate because the model has not yet decided how much of this proposed representation should be incorporated into the final hidden state.

### D. Update Gate (`z_t`)

**Purpose:** Controls the balance between retaining the original previous hidden state and incorporating the candidate hidden state.

Formula:

`z_t = sigmoid(W_z [h_(t-1), x_t] + b_z)`

Where:
- `h_(t-1)` = Original Previous Hidden State
- `x_t` = Current Input
- `W_z` = Update Gate weights
- `b_z` = Update Gate bias

The Update Gate is calculated independently using the original previous hidden state and current input.

It produces values between 0 and 1.

In the convention used here:

- `z_t` controls the contribution of the Candidate Hidden State.
- `1 - z_t` controls the contribution of the Previous Hidden State.

### E. Why Do We Use the Original Previous Hidden State Again?

This is an important concept in GRU.

During candidate computation, the Reset Gate filters the previous hidden state.

However, this filtering is only used in the candidate computation branch. It does not permanently remove information from the original previous hidden state.

The original previous hidden state is still available.

**Why is this necessary?**

Consider that some past information might be suppressed while generating the candidate, but it may still be useful to preserve that information in the final hidden state.

Therefore, GRU maintains two separate paths:

1. **Candidate Path:** Uses filtered past information and current input to generate a proposed representation.
2. **Previous-State Path:** Preserves access to the original previous hidden state.

The Update Gate controls how much information should be retained from the original previous hidden state and how much should be taken from the candidate.

This allows GRU to preserve useful past information instead of automatically replacing it with the candidate.

### F. Final Hidden State (`h_t`)

The final hidden state is calculated by combining the original previous hidden state and candidate hidden state.

Formula:

`h_t = (1 - z_t) * h_(t-1) + z_t * h̃_t`

Where:

- `(1 - z_t) * h_(t-1)` = Contribution from previous hidden state.
- `z_t * h̃_t` = Contribution from candidate hidden state.

Example:

Suppose:

`h_(t-1) = 0.8`

`h̃_t = 0.5`

`z_t = 0.3`

Then:

`h_t = (1 - 0.3) * 0.8 + 0.3 * 0.5`

`h_t = 0.7 * 0.8 + 0.3 * 0.5`

`h_t = 0.56 + 0.15`

`h_t = 0.71`

Therefore, the final hidden state contains contributions from both the original past and the candidate representation.

**Interpretation:**

- If `z_t` is close to 0, more previous information is retained.
- If `z_t` is close to 1, more candidate information is incorporated.

The resulting `h_t` becomes the previous hidden state for the next time step.

## 4. GRU Working Flowchart

![GRU Flowchart](images/gru_flowchart.png)

### Step-by-Step Explanation of the Flowchart

**Step 1: Receive Inputs**

At time step `t`, GRU receives:

- Previous Hidden State (`h_(t-1)`)
- Current Input (`x_t`)

Both inputs are provided to the Reset Gate and Update Gate through separate branches.

**Step 2: Calculate Reset Gate**

`r_t = sigmoid(W_r [h_(t-1), x_t] + b_r)`

The Reset Gate determines how much previous information should be considered while generating the candidate representation.

**Step 3: Filter Previous Hidden State**

`r_t * h_(t-1)`

The Reset Gate output is multiplied element-wise with the original previous hidden state to obtain filtered past information.

This filtered representation is used only in the candidate computation branch.

**Step 4: Generate Candidate Hidden State**

`h̃_t = tanh(W_h [r_t * h_(t-1), x_t] + b_h)`

The filtered past information is concatenated with the current input.

The resulting representation is transformed using weights, bias and the `tanh` activation function to generate the Candidate Hidden State.

This represents the proposed new information for the current time step.

**Step 5: Calculate Update Gate**

`z_t = sigmoid(W_z [h_(t-1), x_t] + b_z)`

The Update Gate independently uses the original previous hidden state and current input.

It determines how much of the original past and candidate representation should contribute to the final hidden state.

**Step 6: Generate Final Hidden State**

`h_t = (1 - z_t) * h_(t-1) + z_t * h̃_t`

The original previous hidden state and candidate hidden state are multiplied by their respective weights and combined.

The resulting `h_t` is the updated representation passed to the next time step.

## 5. Parameter Sharing in GRU

GRU uses shared weights across time steps.

- Reset Gate weights (`W_r`) are reused at every time step.
- Update Gate weights (`W_z`) are reused at every time step.
- Candidate weights (`W_h`) are reused at every time step.
- Their corresponding biases are also shared.

The hidden state changes at every time step, but the parameters remain the same within the same GRU layer.

During training, gradients from different time steps contribute to updating these shared parameters through Backpropagation Through Time (BPTT).

## 6. GRU vs LSTM

| Feature | LSTM | GRU |
|---|---|---|
| Number of gates | 3 | 2 |
| Hidden State | Yes | Yes |
| Separate Cell State | Yes | No |
| Reset Gate | No | Yes |
| Update Gate | No | Yes |
| Output Gate | Yes | No |
| Parameters | Generally more | Generally fewer |
| Computational Complexity | Generally higher | Generally lower |

GRU simplifies LSTM's information-control mechanism.

The Update Gate combines functionality related to retaining previous information and incorporating new candidate information.

The Reset Gate separately controls how previous information is used during candidate computation.

These are functional similarities, not exact mathematical equivalences between individual gates.

## 7. Advantages of GRU

1. **Fewer Parameters:** Generally has fewer parameters than a comparable LSTM architecture.
2. **Faster Training:** Simpler computations can result in faster training.
3. **Lower Computational Cost:** Requires comparatively less memory and computation.
4. **Long-Term Dependencies:** Can preserve relevant past information through gating mechanisms.
5. **Simpler Architecture:** Has fewer components and no separate Cell State.

Note: GRU is not always faster or more accurate than LSTM. Performance depends on the dataset, sequence length, architecture and hardware.

## 8. Limitations of GRU

- Does not maintain a separate Cell State like LSTM.
- Performance can vary depending on the task and dataset.
- Fewer parameters do not guarantee better performance.
- Can still experience vanishing gradients in certain situations.
