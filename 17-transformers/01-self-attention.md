# Self-Attention Mechanism

## 1. What is Self-Attention?

Self-Attention is a mechanism that allows each token in a sequence to look at other tokens in the same sequence and capture relevant contextual information.

The purpose is to generate **contextualized representations** of tokens by incorporating information from other relevant tokens.

### Example

Consider two sentences:

- I deposited money in the bank.
- The river bank was flooded.

The word `bank` has different meanings in these two sentences.

A static embedding assigns the same initial vector to `bank`, regardless of its context.

Self-Attention allows the representation of `bank` to incorporate information from surrounding words, helping the model understand its context.

![alt text](../images/sa1.png)
### Main Idea

Each token:
1. Looks at other tokens.
2. Calculates how relevant they are.
3. Assigns attention weights to them.
4. Combines their information using a weighted sum.
5. Produces a contextualized representation.

---

## 2. Initial Input Embeddings

Before applying Self-Attention, every token is converted into a numerical vector using an embedding layer.

Consider:

`Money Bank Grows`

Assume:
- Vocabulary size = 10,000
- Embedding dimension = 512
- Sequence length = 3

The embedding matrix has shape:

`E = (10000, 512)`

Here:
- 10,000 = Number of unique vocabulary tokens.
- 512 = Embedding dimension.

However, we do not pass the entire vocabulary embedding matrix to Self-Attention.

We retrieve embeddings only for the tokens present in the current sequence.

Therefore:

`X = (3, 512)`

Where:

- X1 = Money embedding
- X2 = Bank embedding
- X3 = Grows embedding

![alt text](../images/sa2.png)
![alt text](../images/sa3.png)
![alt text](../images/sa4.png)
### Important: Vocabulary Size vs Sequence Length

| Parameter | Meaning |
|---|---|
| Vocabulary size | Number of unique tokens in the vocabulary |
| Sequence length | Number of tokens in the current input |
| Embedding dimension | Number of numerical values representing each token |

Increasing the number of words in a sentence increases the number of rows, not the embedding dimension.

For example:

| Sequence length | Embedding dimension | Input shape |
|---:|---:|---|
| 3 | 512 | 3 × 512 |
| 10 | 512 | 10 × 512 |
| 100 | 512 | 100 × 512 |

---

## 3. Query, Key and Value (Q, K, V)

Self-Attention transforms the input embeddings into three different representations:

- Query (Q)
- Key (K)
- Value (V)

These representations are generated using three learnable weight matrices.

`Q = XWq`

`K = XWk`

`V = XWv`

Where:

- X = Input embedding matrix.
- Wq = Query projection matrix.
- Wk = Key projection matrix.
- Wv = Value projection matrix.

### Conceptual Understanding

**Query (Q): What information am I looking for?**

It represents what a token is searching for from other tokens.

**Key (K): What information do I have that might be relevant?**

It represents the information used to determine how relevant a token is to a particular Query.

**Value (V): What information will I actually contribute?**

It contains the representations that will be combined according to the calculated attention weights.

### Example

Consider:

`The bank is near the river.`

When processing `bank`:

- Query: What information should I look for?
- Keys: Which other tokens have information relevant to this Query?
- Values: What representations should be incorporated into the output?

The Query and Key determine the attention weights, while the Value vectors provide the information used to construct the final output.

**Important:** Q, K and V are not human-readable information. They are learned numerical representations.

---
![alt text](../images/sa5.png)
## 4. Why Do We Need Three Different Weight Matrices?

We could directly use the same input embedding as Q, K and V.

That would mean:

`Q = K = V = X`

In this simplified approach, there are no separate learned Q, K and V projections.

However, using separate weight matrices provides flexibility.

### Without Learnable Projections

`Q = K = V = X`

The original input representations are directly used for attention calculations and information aggregation.

### With Learnable Projections

`Q = XWq`

`K = XWk`

`V = XWv`

The model learns different transformations for:

- Searching for relevant information.
- Matching relevant information.
- Providing information to the output.

### Why Is This Useful?

Suppose the model is trained for sentiment classification.

The training objective and backpropagation update the model's trainable parameters.

The Q, K and V projections can learn representations useful for the sentiment classification task.

For Named Entity Recognition, training can encourage representations useful for identifying entities.

Thus, learned projections provide flexibility to adapt attention representations to the training objective.

**Important:** The absence of Wq, Wk and Wv does not mean the entire model has no trainable parameters. The embedding layer or other model components may still be trainable.

---
![alt text](../images/sa6.png)

## 5. Dimensions of Q, K and V

The weight matrices do not have to be square matrices.

Their dimensions depend on the input and desired projection dimensions.

Suppose:

- Input embedding dimension = 512
- Query dimension = 64
- Key dimension = 64
- Value dimension = 128

Then:

| Matrix | Shape |
|---|---|
| X | Sequence length × 512 |
| Wq | 512 × 64 |
| Wk | 512 × 64 |
| Wv | 512 × 128 |
| Q | Sequence length × 64 |
| K | Sequence length × 64 |
| V | Sequence length × 128 |

For a sequence of 3 tokens:

`X = (3, 512)`

`Q = (3, 64)`

`K = (3, 64)`

`V = (3, 128)`

### Important Rules

1. Q and K must have the same feature dimension so their dot products can be calculated.
2. Wq, Wk and Wv do not have to be square.
3. V can have a different feature dimension.
4. The number of rows in Q, K and V corresponds to the sequence length.

---

## 6. Calculating Attention Scores

Once Q and K are generated, we calculate their dot products.

The operation is:

`Score = Q × K^T`

Where K^T represents the transpose of K.

The dot product measures the compatibility between a Query vector and a Key vector.

### Example

Consider three tokens:

`Money Bank Grows`

Assume simplified Q and K matrices:

```text
Q =                  K =

[1  2]               [1  2]
[2  1]               [2  1]
[1  1]               [1  1]
```

Here, Q = K for simplicity.

Now calculate:

`Score = Q × K^T`

```text
       Money  Bank  Grows

Money    5      4      3
Bank     4      5      3
Grows    3      3      2
```

For example:

`s11 = Money Query · Money Key`

`= (1 × 1) + (2 × 2)`

`= 5`

Similarly:

`s12 = Money Query · Bank Key`

`= (1 × 2) + (2 × 1)`

`= 4`

### Understanding the Score Matrix

| Row | Meaning |
|---|---|
| Row 1 | Money's scores against Money, Bank and Grows |
| Row 2 | Bank's scores against Money, Bank and Grows |
| Row 3 | Grows' scores against Money, Bank and Grows |

**Important:** The score matrix does not contain contextualized vectors. It contains relevance scores.

A higher score generally indicates greater compatibility between a Query and a Key.

---

## 7. Scaled Dot-Product Attention

The raw attention scores are divided by the square root of the Key dimension.

Formula:

`Scaled Scores = (Q × K^T) / sqrt(d_k)`

Where:

- Q = Query matrix.
- K = Key matrix.
- d_k = Dimension of each Key vector.

### Why Do We Divide by sqrt(d_k)?

This is an important mathematical concept.

The dot product is:

`Q · K = q1*k1 + q2*k2 + ... + qd*kd`

Assume:

- Query and Key components have zero mean.
- Their components are independent.
- Each component has unit variance.
- Query and Key components are independent of each other.

Under these assumptions, each product has approximately unit variance.

Since the dot product adds d_k such terms:

`Var(Q · K) = d_k`

Therefore, as the dimension increases, the variance of the dot-product scores generally increases.

### Solution: Scaling

We divide the dot product by sqrt(d_k).

`Var((Q · K) / sqrt(d_k)) = d_k / d_k = 1`

This approximately keeps the variance under control.

### What Happens Without Scaling?

If the scores become excessively large in magnitude:

1. Softmax can produce a highly concentrated distribution.
2. Some attention probabilities can approach 1.
3. Other attention probabilities can approach 0.
4. Softmax can enter saturated regions.
5. Gradients can become very small, making learning less effective.

Scaling helps prevent excessive Softmax saturation.

**Important:** This is related to Softmax saturation and small gradients. It should not be confused with the traditional vanishing gradient problem in recurrent neural networks.

### Numerical Example

Suppose:

`Raw scores = [6, 4, 2]`

And:

`sqrt(d_k) = 2`

After scaling:

`Scaled scores = [3, 2, 1]`

Every individual score is divided by the same scaling factor.

---

## 8. Softmax: Converting Scores into Attention Weights

After scaling, Softmax is applied to convert scores into normalized attention weights.

Formula:

`alpha_i = exp(score_i) / sum(exp(score_j))`

### Important: Softmax Is Applied Row-Wise

Consider the scaled score matrix:

```text
[3.0  2.0  1.0]
[1.5  2.5  0.5]
[1.0  1.5  3.5]
```

Softmax is applied separately to every row.

For example:

- Row 1 produces Money's attention weights.
- Row 2 produces Bank's attention weights.
- Row 3 produces Grows' attention weights.

Illustrative Softmax output:

```text
[0.665  0.245  0.090]
[0.245  0.665  0.090]
[0.065  0.107  0.828]
```

Every row sums to approximately 1.

### Why Does Every Row Sum to 1?

Each row represents how much attention a particular Query token gives to all Key tokens.

Therefore, the weights for one Query are normalized across all available Key positions.

For example:

Money:

`0.665 + 0.245 + 0.090 = 1`

Bank:

`0.245 + 0.665 + 0.090 = 1`

Grows:

`0.065 + 0.107 + 0.828 = 1`

### Interpretation

A higher attention weight means that the corresponding Value vector will contribute more to the final contextualized representation.

**Important:** The row sums to 1, not necessarily each column.

---

## 9. Understanding the Value Matrix

The Value matrix contains the actual numerical representations that will be combined to generate the contextualized outputs.

Without separate Value projections:

`V = X`

With a learned Value projection:

`V = XWv`

Each row of V corresponds to a token in the input sequence.

For example:

```text
V =

[1  2]
[3  4]
[5  6]
```

| Token | Value vector |
|---|---|
| Money | [1, 2] |
| Bank | [3, 4] |
| Grows | [5, 6] |

The values are numerical representations, not manually assigned meanings.

### Difference Between Key and Value

| Key | Value |
|---|---|
| Used to calculate attention scores | Used to calculate contextualized outputs |
| Helps determine relevance | Provides the information being aggregated |
| Participates in Q-K matching | Participates in weighted summation |

Both are derived from the input embeddings, but generally through different learned projections.

---

## 10. Calculating the Contextualized Representations

This is the final and most important operation.

After Softmax, we have the Attention Weight Matrix.

We multiply it with the Value Matrix.

`Contextualized Output = Attention Weights × V`

Mathematically:

`C = Softmax(QK^T / sqrt(d_k)) × V`

### Example

Consider three tokens:

`Book Bank Money`

Attention Weight Matrix:

```text
A =

[0.7  0.2  0.1]
[0.2  0.6  0.2]
[0.1  0.3  0.6]
```

Value Matrix:

```text
V =

[1  2]
[3  4]
[5  6]
```

Matrix dimensions:

`A = (3 × 3)`

`V = (3 × 2)`

Therefore:

`C = A × V`

`(3 × 3) × (3 × 2) = (3 × 2)`

### Step 1: Book's Contextualized Vector

Book's attention weights:

`[0.7, 0.2, 0.1]`

Therefore:

`C_book = 0.7 × V_book + 0.2 × V_bank + 0.1 × V_money`

Substitute the Value vectors:

`= 0.7 × [1, 2] + 0.2 × [3, 4] + 0.1 × [5, 6]`

Calculate the first dimension:

`= (0.7 × 1) + (0.2 × 3) + (0.1 × 5)`

`= 0.7 + 0.6 + 0.5`

`= 1.8`

Calculate the second dimension:

`= (0.7 × 2) + (0.2 × 4) + (0.1 × 6)`

`= 1.4 + 0.8 + 0.6`

`= 2.8`

Therefore:

`C_book = [1.8, 2.8]`

### Step 2: Bank's Contextualized Vector

Bank's attention weights:

`[0.2, 0.6, 0.2]`

`C_bank = 0.2 × V_book + 0.6 × V_bank + 0.2 × V_money`

First dimension:

`= (0.2 × 1) + (0.6 × 3) + (0.2 × 5)`

`= 0.2 + 1.8 + 1.0`

`= 3.0`

Second dimension:

`= (0.2 × 2) + (0.6 × 4) + (0.2 × 6)`

`= 0.4 + 2.4 + 1.2`

`= 4.0`

Therefore:

`C_bank = [3, 4]`

### Step 3: Money's Contextualized Vector

Money's attention weights:

`[0.1, 0.3, 0.6]`

`C_money = 0.1 × V_book + 0.3 × V_bank + 0.6 × V_money`

First dimension:

`= (0.1 × 1) + (0.3 × 3) + (0.6 × 5)`

`= 0.1 + 0.9 + 3.0`

`= 4.0`

Second dimension:

`= (0.1 × 2) + (0.3 × 4) + (0.6 × 6)`

`= 0.2 + 1.2 + 3.6`

`= 5.0`

Therefore:

`C_money = [4, 5]`

### Final Contextualized Output Matrix

```text
C =

[1.8  2.8]    Book
[3.0  4.0]    Bank
[4.0  5.0]    Money
```

Each row represents the new contextualized representation of its corresponding input token.

### Important Concept

The same calculation can be expressed in two ways.

Individual vector notation:

`C_book = alpha1*V1 + alpha2*V2 + alpha3*V3`

Matrix notation:

`C = A × V`

Both represent exactly the same mathematical operation.

Matrix multiplication simply calculates the contextualized representations of all tokens together.

---

## 11. Why Does the Contextualized Vector Dimension Remain Fixed?

Suppose:

- Sequence length = 100
- Value dimension = 512

Then:

`A = (100 × 100)`

`V = (100 × 512)`

Multiplication:

`C = (100 × 100) × (100 × 512)`

`C = (100 × 512)`

Each token receives a 512-dimensional contextualized representation.

### Why?

Consider the contextualized vector of one token:

`C_token = alpha1*V1 + alpha2*V2 + ... + alpha100*V100`

Each Value vector has 512 dimensions.

The weighted sum adds corresponding dimensions together.

Therefore, even though 100 Value vectors contribute to the result, the final vector still contains 512 dimensions.

### Remember

- Sequence length determines how many contextualized vectors are produced.
- Value dimension determines the number of dimensions in each contextualized vector.

| Sequence length | Value dimension | Output shape |
|---:|---:|---|
| 3 | 512 | 3 × 512 |
| 10 | 512 | 10 × 512 |
| 100 | 512 | 100 × 512 |

---

## 12. Complete Scaled Dot-Product Attention Formula

The entire operation can be represented using one formula:

`Attention(Q, K, V) = Softmax(QK^T / sqrt(d_k))V`

Breakdown:

1. `QK^T` → Calculate attention scores.
2. `/ sqrt(d_k)` → Scale the scores.
3. `Softmax()` → Convert scores into normalized attention weights.
4. `× V` → Calculate weighted combinations of Value vectors.
5. Result → Contextualized representations.

### Complete Flow

```text
Input Embeddings (X)
         |
         |
    ----------------
    |       |      |
    Wq      Wk     Wv
    |       |      |
    Q       K      V
    |       |
    Q × K^T |
       |    |
       Score Matrix
            |
        Scaling
            |
          Softmax
            |
    Attention Weights
            |
            ×
            V
            |
    Contextualized Output
```

---

## 13. Multi-Head Attention

So far, we have discussed a single attention head.

However, Transformers generally use Multi-Head Attention.

### Why Multiple Heads?

A single attention head learns one set of attention relationships.

Multiple heads allow the model to learn different types of relationships simultaneously.

For example:

- One head may learn syntactic relationships.
- Another may focus on semantic relationships.
- Another may capture long-distance dependencies.

These are illustrative interpretations; the model is not explicitly assigned these roles.

### How Does Multi-Head Attention Work?

Each head has its own learned projection matrices.

For head i:

`head_i = Attention(XWq_i, XWk_i, XWv_i)`

Each head independently:

1. Generates Q, K and V.
2. Calculates attention scores.
3. Applies scaling.
4. Applies Softmax.
5. Multiplies attention weights with V.

The outputs of all heads are concatenated.

`MultiHead(Q,K,V) = Concat(head1, head2, ..., head_h)Wo`

Where:

- h = Number of attention heads.
- Wo = Final output projection matrix.

### Example

Assume:

- Model dimension = 512
- Number of heads = 8
- Each head dimension = 64

Because:

`512 / 8 = 64`

Each head produces a contextualized representation of dimension 64.

Concatenating all 8 heads:

`8 × 64 = 512`

The concatenated representation is then passed through the output projection Wo.

In the standard configuration, the final output dimension remains 512.

---

## 14. Self-Attention vs Multi-Head Attention

| Self-Attention (Single Head) | Multi-Head Attention |
|---|---|
| Uses one set of Q, K, V projections | Uses separate projections for each head |
| Learns one attention pattern per layer | Learns multiple attention patterns |
| Produces one contextualized representation per token | Combines outputs from multiple heads |
| Simpler architecture | More expressive architecture |

---

## 15. Important Concepts to Remember

| Concept | Meaning |
|---|---|
| Embedding | Initial numerical representation of a token |
| Query | Representation used to search for relevant information |
| Key | Representation used to determine relevance |
| Value | Representation used to provide information to the output |
| Attention Score | Compatibility between a Query and a Key |
| Scaling | Divides scores by sqrt(d_k) |
| Softmax | Converts scores into normalized attention weights |
| Attention Weight | Importance assigned to a particular Value vector |
| Contextualized Vector | Weighted combination of Value vectors |
| Multi-Head Attention | Multiple attention heads operating in parallel |

### Important Distinctions

1. Score matrix rows contain attention scores, not contextualized vectors.
2. Softmax output rows contain attention weights.
3. Multiplying attention weights with V produces contextualized vectors.
4. Softmax is applied row-wise.
5. Each row of the final output corresponds to one input token.
6. Vocabulary size and sequence length are different.
7. Increasing sequence length does not automatically increase embedding dimension.
8. Q and K must have compatible dimensions for dot-product attention.
9. V supplies the representations used in the weighted sum.
10. Scaling controls score magnitude and helps prevent Softmax saturation.

---
