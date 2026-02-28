# GPT-2 Architecture Explanation

## 1. Causal Self-Attention (The Core Mechanism)

### What is Self-Attention?

Self-attention allows each token in a sequence to "look at" and "attend to" other tokens to understand relationships. For example, in "The cat sat on the mat", the word "it" should attend to "cat" to understand what "it" refers to.

### Why "Causal"?

**Causal** means the model can only look at **previous tokens**, not future ones. This is crucial for language modeling because:
- During training: We predict the next token given previous tokens
- During generation: We generate one token at a time, so future tokens don't exist yet

### Step-by-Step Breakdown

Let's trace through the `CausalSelfAttention` class:

#### Step 1: Projections (Lines 22, 36)

```python
self.c_attn = nn.Linear(n_embd, 3 * n_embd)  # Creates Q, K, V all at once
q, k, v = self.c_attn(x).split(n_embd, dim=2)
```

**What happens:**
- Input: `x` has shape `(batch_size, sequence_length, embedding_dim)`
- Example: `(1, 10, 768)` = 1 batch, 10 tokens, 768-dimensional embeddings
- We create **Query (Q)**, **Key (K)**, and **Value (V)** vectors from the input
- Think of it as: "What am I looking for?" (Q), "What do I represent?" (K), "What information do I contain?" (V)

#### Step 2: Multi-Head Splitting (Lines 37-39)

```python
k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, nh, T, hs)
q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
```

**What happens:**
- Instead of one attention mechanism, we use **multiple heads** (e.g., 12 heads)
- Each head learns different types of relationships:
  - Head 1 might focus on subject-verb relationships
  - Head 2 might focus on adjective-noun relationships
  - Head 3 might focus on long-range dependencies
- We split the embedding dimension: `768 / 12 = 64` dimensions per head

**Visual:**
```
Single head:  [768 dims] → attention
Multi-head:   [768 dims] → split into 12 heads of 64 dims each → 12 parallel attentions
```

#### Step 3: Scaled Dot-Product Attention (Line 42)

```python
att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
```

**What happens:**
- `q @ k.transpose(-2, -1)` computes similarity scores between queries and keys
- Result: `(batch, n_heads, seq_len, seq_len)` attention matrix
- Each entry `att[i, j]` = "how much should token i attend to token j"
- We scale by `1/sqrt(head_dim)` to prevent large dot products from saturating softmax

**Example attention matrix (before masking):**
```
        Token0  Token1  Token2  Token3
Token0   0.8     0.1     0.05    0.05
Token1   0.3     0.5     0.15    0.05
Token2   0.1     0.2     0.6     0.1
Token3   0.05    0.1     0.2     0.65
```

#### Step 4: Apply Causal Mask (Lines 44-51)

```python
# Create lower triangular matrix (mask)
mask = torch.tril(torch.ones(seq_len, seq_len))
att = att.masked_fill(mask == 0, float('-inf'))
```

**What happens:**
- We create a **lower triangular mask** (1s below diagonal, 0s above)
- Set future positions to `-inf` so they become 0 after softmax
- This enforces causality: token i can only attend to tokens 0 to i

**Visual:**
```
Before masking:          After masking (causal):
    0  1  2  3             0  1  2  3
0  ✓  ✓  ✓  ✓          0  ✓  ✗  ✗  ✗
1  ✓  ✓  ✓  ✓    →     1  ✓  ✓  ✗  ✗
2  ✓  ✓  ✓  ✓          2  ✓  ✓  ✓  ✗
3  ✓  ✓  ✓  ✓          3  ✓  ✓  ✓  ✓

✓ = can attend, ✗ = cannot attend (masked)
```

**After softmax, masked positions become 0:**
```
        Token0  Token1  Token2  Token3
Token0   1.0     0.0     0.0     0.0    ← can only see itself
Token1   0.6     0.4     0.0     0.0    ← can see tokens 0-1
Token2   0.2     0.3     0.5     0.0    ← can see tokens 0-2
Token3   0.1     0.2     0.3     0.4    ← can see all previous
```

#### Step 5: Apply Attention to Values (Line 55)

```python
y = att @ v  # (B, nh, T, hs)
```

**What happens:**
- Multiply attention weights by value vectors
- Each token's output is a **weighted sum** of all value vectors it can attend to
- Tokens with high attention scores contribute more to the output

#### Step 6: Concatenate Heads (Line 58)

```python
y = y.transpose(1, 2).contiguous().view(B, T, C)
```

**What happens:**
- Combine all attention heads back into full embedding dimension
- `(batch, n_heads, seq_len, head_dim)` → `(batch, seq_len, embedding_dim)`

#### Step 7: Output Projection (Line 61)

```python
y = self.resid_dropout(self.c_proj(y))
```

**What happens:**
- Final linear transformation to shape the output
- Dropout for regularization

---

## 2. MLP (Feedforward Network)

The MLP is simpler - it's just two linear layers with GELU activation:

```python
x → Linear(expand to 4x) → GELU → Linear(back to original) → Dropout
```

**Purpose:**
- Processes the attention output
- Adds non-linearity (GELU is smoother than ReLU)
- Expands to 4x dimensions for more capacity, then compresses back

**Why 4x expansion?**
- More parameters = more expressive power
- Common pattern in transformers

---

## 3. Transformer Block

The Block combines attention and MLP with **residual connections** and **layer normalization**:

```python
x = x + self.attn(self.ln_1(x))  # Residual connection around attention
x = x + self.mlp(self.ln_2(x))   # Residual connection around MLP
```

**Key concepts:**

1. **Layer Normalization (Pre-norm):**
   - Normalizes inputs before attention/MLP
   - Stabilizes training
   - `ln_1` normalizes before attention, `ln_2` before MLP

2. **Residual Connections:**
   - `x + attention(x)` allows gradients to flow directly
   - Prevents vanishing gradients in deep networks
   - Enables learning identity mappings when needed

**Visual flow:**
```
Input x
  ↓
LayerNorm → Attention → + (residual) → Output1
  ↑                      ↑
  └──────────────────────┘

Output1
  ↓
LayerNorm → MLP → + (residual) → Final Output
  ↑                ↑
  └────────────────┘
```

---

## 4. Full GPT-2 Model

### Architecture Flow:

```
Token IDs (integers)
  ↓
Token Embeddings (wte) ──┐
                         ├─→ Add together → Dropout
Position Embeddings (wpe)┘
  ↓
[Transformer Block 1]
  ↓
[Transformer Block 2]
  ↓
...
  ↓
[Transformer Block N]
  ↓
Final LayerNorm
  ↓
Language Modeling Head (Linear layer)
  ↓
Logits (vocab_size probabilities for each position)
```

### Key Components:

1. **Token Embeddings (`wte`):**
   - Converts token IDs to dense vectors
   - Learnable: similar tokens get similar embeddings

2. **Position Embeddings (`wpe`):**
   - Encodes position information
   - Allows model to understand word order
   - Added to token embeddings

3. **Stack of Transformer Blocks:**
   - Each block refines the representations
   - Deeper = more complex understanding
   - GPT-2 uses 12-48 layers depending on size

4. **Language Modeling Head:**
   - Final linear layer: `(batch, seq_len, embedding_dim)` → `(batch, seq_len, vocab_size)`
   - Outputs logits (unnormalized probabilities) for next token prediction
   - Weight tying: shares weights with token embeddings (saves parameters, improves performance)

### Forward Pass Example:

Input: `[101, 2023, 2003, 1037, 3231]` (token IDs for "The cat sat on")

1. Embed: `(5, 768)` - 5 tokens, 768-dim embeddings
2. Add position embeddings
3. Pass through 12 transformer blocks
4. Each block refines understanding
5. Final output: `(5, 50257)` - probabilities for next token at each position
6. We use the last position's logits to predict the next token

---

## 5. Generation Process

The `generate` method works autoregressively:

```python
for each new token to generate:
    1. Take current sequence (or last block_size tokens)
    2. Forward pass → get logits for next token
    3. Apply temperature (controls randomness)
    4. Optionally apply top-k filtering (only consider top k tokens)
    5. Sample from probability distribution
    6. Append to sequence
    7. Repeat
```

**Temperature:**
- `temperature = 1.0`: Normal sampling
- `temperature < 1.0`: More deterministic (picks likely tokens)
- `temperature > 1.0`: More creative/random

**Top-k:**
- Only consider top k most likely tokens
- Prevents sampling very unlikely tokens
- Improves quality

---

## Summary: Why This Architecture Works

1. **Causal Attention:** Enables autoregressive generation (predict next token)
2. **Multi-Head Attention:** Captures different types of relationships simultaneously
3. **Residual Connections:** Allows deep networks to train effectively
4. **Layer Normalization:** Stabilizes training
5. **Stacked Blocks:** Each layer builds more complex understanding
6. **Weight Tying:** Efficient use of parameters

The model learns to predict the next token by understanding patterns in the training data, building up from simple word associations to complex semantic and syntactic relationships.

