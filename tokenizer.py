"""
Simple tokenizer for GPT-2 training
Uses tiktoken (OpenAI's tokenizer) or a simple character-level tokenizer as fallback
"""
import os
import pickle
from typing import List, Optional

try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False
    print("Warning: tiktoken not available. Using simple character-level tokenizer.")


class SimpleTokenizer:
    """Simple character-level tokenizer"""
    
    def __init__(self):
        self.chars = None
        self.stoi = None
        self.itos = None
        self.vocab_size = None
        
    def train(self, text: str):
        """Train tokenizer on text"""
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}
        self.chars = chars
        
    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs"""
        if self.stoi is None:
            raise ValueError("Tokenizer not trained. Call train() first.")
        return [self.stoi.get(c, 0) for c in text]
    
    def decode(self, tokens: List[int]) -> str:
        """Decode token IDs to text"""
        if self.itos is None:
            raise ValueError("Tokenizer not trained. Call train() first.")
        return ''.join([self.itos.get(i, '') for i in tokens])
    
    def save(self, path: str):
        """Save tokenizer to file"""
        with open(path, 'wb') as f:
            pickle.dump({
                'chars': self.chars,
                'stoi': self.stoi,
                'itos': self.itos,
                'vocab_size': self.vocab_size
            }, f)
    
    def load(self, path: str):
        """Load tokenizer from file"""
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.chars = data['chars']
            self.stoi = data['stoi']
            self.itos = data['itos']
            self.vocab_size = data['vocab_size']


class GPT2Tokenizer:
    """Wrapper for GPT-2 tokenizer using tiktoken or SimpleTokenizer"""
    
    def __init__(self, use_tiktoken: bool = True):
        self.use_tiktoken = use_tiktoken and TIKTOKEN_AVAILABLE
        if self.use_tiktoken:
            self.tokenizer = tiktoken.get_encoding("gpt2")
            self.vocab_size = self.tokenizer.n_vocab
        else:
            self.tokenizer = SimpleTokenizer()
            self.vocab_size = None
    
    def train(self, text: str):
        """Train tokenizer (only for SimpleTokenizer)"""
        if not self.use_tiktoken:
            self.tokenizer.train(text)
            self.vocab_size = self.tokenizer.vocab_size
    
    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs"""
        if self.use_tiktoken:
            return self.tokenizer.encode(text)
        else:
            return self.tokenizer.encode(text)
    
    def decode(self, tokens: List[int]) -> str:
        """Decode token IDs to text"""
        if self.use_tiktoken:
            return self.tokenizer.decode(tokens)
        else:
            return self.tokenizer.decode(tokens)
    
    def save(self, path: str):
        """Save tokenizer"""
        if not self.use_tiktoken:
            self.tokenizer.save(path)
        else:
            # For tiktoken, just save a flag
            with open(path, 'wb') as f:
                pickle.dump({'use_tiktoken': True}, f)
    
    def load(self, path: str):
        """Load tokenizer"""
        if not self.use_tiktoken:
            self.tokenizer.load(path)
            self.vocab_size = self.tokenizer.vocab_size
        else:
            # For tiktoken, just verify
            with open(path, 'rb') as f:
                data = pickle.load(f)
                assert data.get('use_tiktoken', False)

