"""
GPT-2 Model Implementation from Scratch
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class CausalSelfAttention(nn.Module):
    """
    Causal self-attention mechanism for GPT-2
    
    This is the core of GPT-2. It allows each token to attend to previous tokens
    (but not future ones) to understand context and relationships.
    
    Key concepts:
    - Query (Q): "What am I looking for?"
    - Key (K): "What do I represent?"
    - Value (V): "What information do I contain?"
    - Causal mask: Prevents looking at future tokens (enforces autoregressive property)
    """
    
    def __init__(self, n_embd, n_head, dropout=0.1):
        super().__init__()
        assert n_embd % n_head == 0  # Embedding dim must be divisible by num heads
        
        self.n_embd = n_embd      # Total embedding dimension (e.g., 768)
        self.n_head = n_head      # Number of attention heads (e.g., 12)
        self.head_dim = n_embd // n_head  # Dimension per head (e.g., 64)
        
        # Single linear layer that produces Q, K, V all at once (more efficient)
        # Input: (B, T, n_embd) → Output: (B, T, 3 * n_embd)
        self.c_attn = nn.Linear(n_embd, 3 * n_embd)
        
        # Output projection: transforms attention output back to embedding dimension
        self.c_proj = nn.Linear(n_embd, n_embd)
        
        # Regularization: prevents overfitting
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        
        # Causal mask: lower triangular matrix (1s below diagonal, 0s above)
        # This mask ensures tokens can only attend to previous tokens
        # Shape: (1, 1, 1024, 1024) - pre-allocated for sequences up to 1024 tokens
        self.register_buffer("bias", torch.tril(torch.ones(1, 1, 1024, 1024)))
        
    def forward(self, x):
        """
        Forward pass of causal self-attention
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, embedding_dim)
        
        Returns:
            Output tensor of same shape as input
        """
        B, T, C = x.size()  # Batch size, Sequence length, Embedding dimension
        
        # STEP 1: Compute Query, Key, Value from input
        # Split the 3*n_embd output into Q, K, V (each of size n_embd)
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        
        # STEP 2: Reshape for multi-head attention
        # Split embedding dimension across heads and transpose for efficient computation
        # (B, T, n_embd) → (B, T, n_head, head_dim) → (B, n_head, T, head_dim)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        
        # STEP 3: Scaled dot-product attention
        # Compute attention scores: how much should each token attend to each other token
        # q @ k^T gives similarity scores, scaled by sqrt(head_dim) to prevent large values
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        # att shape: (B, n_head, T, T) - attention matrix for each head
        
        # STEP 4: Apply causal mask (THE KEY TO CAUSALITY!)
        # Mask out future positions by setting them to -inf
        # After softmax, -inf becomes 0, so tokens can't attend to future tokens
        seq_len = att.size(-1)
        if seq_len <= self.bias.size(-1):
            # Use pre-allocated mask if sequence is short enough
            att = att.masked_fill(self.bias[:, :, :seq_len, :seq_len] == 0, float('-inf'))
        else:
            # For longer sequences, create mask on the fly
            mask = torch.tril(torch.ones(seq_len, seq_len, device=att.device))
            att = att.masked_fill(mask == 0, float('-inf'))
        
        # STEP 5: Apply softmax to get attention probabilities
        # Each row sums to 1, representing how attention is distributed
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)  # Regularization
        
        # STEP 6: Apply attention weights to values
        # Weighted sum: tokens with higher attention scores contribute more
        y = att @ v  # (B, n_head, T, head_dim)
        
        # STEP 7: Concatenate all heads back together
        # (B, n_head, T, head_dim) → (B, T, n_head, head_dim) → (B, T, n_embd)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        
        # STEP 8: Final output projection and dropout
        y = self.resid_dropout(self.c_proj(y))
        return y


class MLP(nn.Module):
    """Multi-layer perceptron (feedforward network)"""
    
    def __init__(self, n_embd, dropout=0.1):
        super().__init__()
        self.c_fc = nn.Linear(n_embd, 4 * n_embd)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    """Transformer block: attention + feedforward"""
    
    def __init__(self, n_embd, n_head, dropout=0.1):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, dropout)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd, dropout)
        
    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT2(nn.Module):
    """GPT-2 Model"""
    
    def __init__(
        self,
        vocab_size=50257,  # GPT-2 vocab size
        n_embd=768,        # Embedding dimension
        n_layer=12,        # Number of transformer blocks
        n_head=12,         # Number of attention heads
        block_size=1024,   # Context length
        dropout=0.1,
    ):
        super().__init__()
        self.block_size = block_size
        
        # Token and position embeddings
        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)
        
        # Transformer blocks
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, dropout) for _ in range(n_layer)])
        
        # Final layer norm
        self.ln_f = nn.LayerNorm(n_embd)
        
        # Language modeling head
        self.head = nn.Linear(n_embd, vocab_size, bias=False)
        
        # Tie weights (optional but common in GPT-2)
        self.head.weight = self.wte.weight
        
        # Initialize weights
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)
    
    def forward(self, idx, targets=None):
        B, T = idx.size()
        
        # Token embeddings
        tok_emb = self.wte(idx)  # (B, T, n_embd)
        
        # Position embeddings
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        pos_emb = self.wpe(pos)  # (T, n_embd)
        
        # Combine embeddings
        x = self.drop(tok_emb + pos_emb)
        
        # Pass through transformer blocks
        x = self.blocks(x)
        
        # Final layer norm
        x = self.ln_f(x)
        
        # Language modeling head
        logits = self.head(x)
        
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        
        return logits, loss
    
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Generate text given a context
        """
        for _ in range(max_new_tokens):
            # Crop context to block_size
            idx_cond = idx[:, -self.block_size:]
            
            # Get predictions
            logits, _ = self(idx_cond)
            
            # Focus on last time step
            logits = logits[:, -1, :] / temperature
            
            # Optionally apply top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float('Inf')
            
            # Apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1)
            
            # Sample from distribution
            idx_next = torch.multinomial(probs, num_samples=1)
            
            # Append sampled index to sequence
            idx = torch.cat((idx, idx_next), dim=1)
        
        return idx

