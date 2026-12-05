# Multi-Head Attention

## 1. Why Do We Use Multi-Head Attention?

In Single-Head Self-Attention, the model uses one set of Query, Key and Value projection matrices (`WQ`, `WK`, `WV`) to calculate attention.

However, a sentence can contain multiple types of relationships between words. Using multiple attention heads allows the model to capture different relationships and perspectives simultaneously.

### Example

Consider the sentence:

**"The man saw the astronomer with the telescope."**

This sentence has two possible interpretations:

1. The man used a telescope to see the astronomer.
2. The astronomer had a telescope, and the man saw him.

Different attention heads may learn to focus on different relationships:

- Head 1 may learn a relationship between `saw` and `telescope` (the telescope as an instrument).
- Head 2 may learn a relationship between `astronomer` and `telescope` (the telescope associated with the astronomer).

This can help the model capture different perspectives and contextual relationships.

**Important:** These roles are not manually assigned to attention heads. They are learned during training. Also, each head is not guaranteed to learn one specific interpretation or grammatical relationship.
![alt text](../images/ma-1.png)

## 2. How Does Multi-Head Attention Work?

Suppose:
- `d_model = 512`
- Number of heads = 8
- Dimension of each head = 64

### Step 1: Separate Projections

Each attention head has its own learnable projection matrices:

- `WQ`
- `WK`
- `WV`

Each head independently generates its Query, Key and Value matrices.

### Step 2: Scaled Dot-Product Attention

Each head independently calculates attention:

`head_i = Attention(Q_i, K_i, V_i)`

Each head produces a contextual representation of dimension 64 per token.

### Step 3: Concatenation

The outputs of all 8 heads are concatenated:

`8 × 64 = 512 dimensions`

### Step 4: Output Projection

The concatenated output is multiplied by a learnable output projection matrix `W_O`.

`MultiHead(Q,K,V) = Concat(head_1, head_2, ..., head_8) W_O`

This projection combines information from different attention heads and produces the final output dimension of 512.

## 3. Output Shape

Suppose the input sequence contains 10 tokens.

- Each head produces: `(10, 64)`
- Concatenated output: `(10, 512)`
- Final output after `W_O`: `(10, 512)`

![alt text](../images/ma-2.png)

## Key Takeaways

- Multiple attention heads operate independently and in parallel.
- Each head has separate learnable Q, K and V projection matrices.
- Different heads can learn different relationships between tokens.
- Concatenation combines the outputs of all heads.
- The final learnable projection `W_O` combines information from different heads.

**In short:** Multi-Head Attention allows the model to capture multiple types of relationships and contextual perspectives simultaneously rather than relying on a single attention operation.