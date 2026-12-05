# Positional Encoding in Transformers

## 1. Why Do We Need Positional Encoding?

Self-Attention calculates relationships between tokens, but it does not inherently understand the order in which tokens appear.

For example:

- `The dog chased the cat`
- `The cat chased the dog`

Both sentences contain the same words, but their meanings are different because their word positions have changed.

Therefore, Transformers need **Positional Encoding** to provide information about the position of each token.

## 2. How Does Positional Encoding Work?

Let's first understand the basic idea.

We can use sine and cosine functions to generate positional values.

For a token at position `pos`, suppose we use:

- `sin(pos)`
- `cos(pos)`

This gives us two values representing that position.

However, sine and cosine are periodic functions. Their values keep oscillating between -1 and 1.

As positions increase, their coordinates on the unit circle keep rotating. Consequently, different positions can have identical or very similar coordinates, especially when considering only a single frequency.

**So, using only one sine-cosine pair may not provide sufficiently distinctive positional representations.**

## 3. Using Multiple Sine-Cosine Frequencies

To address this, the original Transformer uses multiple sine and cosine waves with different frequencies.

Suppose `d_model = 6`.

We have 6 positional encoding dimensions, arranged into 3 sine-cosine pairs:

- Pair 1: One sine wave and one cosine wave at frequency 1.
- Pair 2: One sine wave and one cosine wave at a lower frequency.
- Pair 3: One sine wave and one cosine wave at an even lower frequency.

Each pair produces two coordinates for a given position.

Therefore, every position gets a vector containing coordinates from multiple frequencies.

For example, position 2 gets one sine-cosine pair from each of the three frequencies. Position 3 gets another set of coordinates from those same three frequencies.

Because each frequency changes at a different rate, the combined positional patterns become more distinctive, reducing the possibility of different positions having the same or very similar overall representation.

**Important:** Multiple frequencies reduce positional ambiguity; they do not mathematically guarantee that every possible position has a unique encoding.

## 4. Sinusoidal Positional Encoding Formula

The original Transformer paper uses the following formulas:

`PE(pos, 2i) = sin(pos / 10000^(2i / d_model))`

`PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))`

Where:

- `pos`: Position of the token (0, 1, 2, 3, ...)
- `i`: Index of the sine-cosine pair (0, 1, 2, ...)
- `d_model`: Embedding dimension of the Transformer.
- `2i`: Even dimension uses sine.
- `2i+1`: Odd dimension uses cosine.

Each pair uses the same frequency: one sine value and one cosine value.

## 5. Understanding How the Formula Creates Different Frequencies

Consider `d_model = 6`.

There are 6 dimensions, forming 3 sine-cosine pairs.

The denominator for each pair is:

| Pair index (`i`) | Denominator |
|---|---:|
| 0 | 10000^(0/6) = 1 |
| 1 | 10000^(2/6) ≈ 21.54 |
| 2 | 10000^(4/6) ≈ 464.16 |

Notice that the denominator increases with the pair index.

- Smaller denominator → faster-changing sine/cosine values → higher frequency.
- Larger denominator → slower-changing sine/cosine values → lower frequency.

Thus, different dimension pairs capture positional patterns at different scales.

The value `10000` is a design choice from the original Transformer architecture. It controls the range of frequencies.

## 6. Example: Positional Encoding for Position 2

Consider:

`pos = 2`

`d_model = 6`

Using the formula:

`PE(2) = [sin(2), cos(2), sin(2/21.54), cos(2/21.54), sin(2/464.16), cos(2/464.16)]`

Approximately:

`PE(2) = [0.909, -0.416, 0.093, 0.996, 0.004, 1.000]`

This is the positional encoding vector for position 2.

The same process is repeated for every token position in the sequence.

## 7. How Is Positional Encoding Added to Token Embeddings?

The positional encoding vector is added to the token embedding using element-wise addition.

`Input = Token Embedding + Positional Encoding`

For example:

Token embedding:

`[0.2, 0.5, 0.1, 0.7, 0.3, 0.8]`

Positional encoding:

`[0.9, -0.4, 0.1, 1.0, 0.0, 1.0]`

Result:

`[1.1, 0.1, 0.2, 1.7, 0.3, 1.8]`

The resulting vector contains both token information and positional information.

Both vectors must have the same dimension (`d_model`) for element-wise addition.
