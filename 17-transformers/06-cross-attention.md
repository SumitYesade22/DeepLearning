# Cross-Attention in Transformer Decoder

## 1. What is Cross-Attention?

Cross-Attention is an attention mechanism in which **Query (Q) comes from one sequence, while Key (K) and Value (V) come from another sequence.**

In the Transformer Encoder-Decoder architecture:

- Query (Q) comes from the Decoder.
- Key (K) comes from the Encoder.
- Value (V) comes from the Encoder.

It allows the Decoder to retrieve relevant information from the Encoder's input sequence while generating the output sequence.

## 2. Why Do We Need Cross-Attention?

Consider a machine translation task:

- Encoder input: `I love cats`
- Decoder output: `J'aime les chats`

The Encoder processes the English sentence and generates contextual representations for its tokens.

The Decoder generates the French translation.

However, the Decoder also needs information from the original English sentence to decide which French word to generate.

**Problem:** Masked Self-Attention only allows the Decoder to access information from its own available target tokens. It does not directly access the Encoder's representations.

**Solution:** Cross-Attention allows the Decoder to look at the Encoder's outputs and retrieve relevant information.

## 3. How Does Cross-Attention Work?

Cross-Attention takes place after Masked Self-Attention in each Decoder layer.

### Step 1: Encoder Outputs

The Encoder processes the source sentence and produces final contextual representations.

Let:

`Encoder Output = H`

These representations contain contextual information about the source tokens.

### Step 2: Decoder Masked Self-Attention

The Decoder first performs Masked Self-Attention on its available target tokens.

For example:

`<BOS> J'aime`

Each token receives a contextual representation based only on its allowed previous and current tokens.

After the Add & Norm operation, these representations are passed to Cross-Attention.

Let:

`Decoder Representation = D`

### Step 3: Generate Query, Key and Value

Q, K and V are generated using separate learnable weight matrices.

**Query comes from Decoder:**

`Q = D × Wq`

**Key comes from Encoder:**

`K = H × Wk`

**Value comes from Encoder:**

`V = H × Wv`

Important:
- Decoder representations are projected using Wq.
- Encoder outputs are projected using Wk and Wv.
- Encoder outputs are not directly used as Key and Value; they are first projected.

### Step 4: Calculate Attention Scores

The Decoder Query vectors are compared with the Encoder Key vectors using dot product.

`Scores = Q × K^T`

This calculates how relevant each Encoder token is to each Decoder token.

### Step 5: Scaling

The attention scores are divided by the square root of the Key dimension.

`Scaled Scores = Q × K^T / √d_k`

This prevents dot-product values from becoming excessively large.

### Step 6: Softmax

Softmax converts the scaled scores into attention probabilities.

`Attention Weights = softmax(Q × K^T / √d_k)`

Each Decoder token gets an attention distribution over the Encoder tokens.

### Step 7: Weighted Sum of Values

The attention weights are multiplied by the Encoder Value vectors.

`Cross-Attention Output = Attention Weights × V`

This produces a context-aware representation for every Decoder position.

The output combines relevant information from the Encoder sequence.

## 4. What Does Cross-Attention Output Contain?

The Cross-Attention output contains information retrieved from the Encoder, weighted according to the relevance calculated by the Decoder Queries.

For example, suppose the Decoder is generating the next French word and its attention weights are:

| Encoder token | Attention weight |
|---|---:|
| I | 0.05 |
| love | 0.10 |
| cats | 0.85 |

The resulting context vector is:

`Context = 0.05 × V_I + 0.10 × V_love + 0.85 × V_cats`

The Decoder receives more information from the representation of `cats` in this example.

Note: An attention weight does not directly represent the probability of generating a particular output word.

## 5. What Happens After Cross-Attention?

The Cross-Attention output goes through:

1. Residual Connection + Layer Normalization (Add & Norm).
2. Feed Forward Network (FFN).
3. Residual Connection + Layer Normalization (Add & Norm).

The resulting representation is passed to the next Decoder layer, if one exists.

After the final Decoder layer:

- The final representations pass through a Linear layer.
- Softmax converts the logits into vocabulary probabilities.
- The next output token is selected according to the decoding strategy.

## 6. Self-Attention vs Cross-Attention

| Property | Masked Self-Attention | Cross-Attention |
|---|---|---|
| Query source | Decoder | Decoder |
| Key source | Decoder | Encoder |
| Value source | Decoder | Encoder |
| Main purpose | Access previous/current target-token information | Retrieve relevant source-sequence information |
| Masking | Causal mask | Usually no causal mask over Encoder positions |

## 7. Important Points to Remember

- Cross-Attention connects the Encoder and Decoder.
- Query comes from the Decoder's representation after Masked Self-Attention and its Add & Norm.
- Key and Value come from the Encoder's final outputs.
- Q, K and V are generated using separate learnable projection matrices.
- Attention weights determine how much information to retrieve from each Encoder position.
- The weighted sum of Values becomes the Cross-Attention output.
- Cross-Attention output is combined with the Decoder's existing representation through a residual connection.
- Cross-Attention is performed in every Decoder layer in the standard Transformer architecture.