"""
Data loading and preprocessing utilities
"""
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Optional
import os


class TextDataset(Dataset):
    """Dataset for text data"""
    
    def __init__(self, text: str, block_size: int, tokenizer):
        self.block_size = block_size
        self.tokenizer = tokenizer
        
        # Tokenize the entire text
        if isinstance(text, str):
            self.data = tokenizer.encode(text)
        else:
            self.data = text
        
    def __len__(self):
        return len(self.data) - self.block_size
    
    def __getitem__(self, idx):
        chunk = self.data[idx:idx + self.block_size + 1]
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y


def load_text_file(file_path: str) -> str:
    """Load text from a file"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()


def get_dataloader(
    text: str,
    tokenizer,
    block_size: int,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0
) -> DataLoader:
    """Create a DataLoader from text"""
    dataset = TextDataset(text, block_size, tokenizer)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    )


def download_shakespeare():
    """Download Shakespeare dataset for training"""
    import urllib.request
    url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
    file_path = 'data/shakespeare.txt'
    
    os.makedirs('data', exist_ok=True)
    
    if not os.path.exists(file_path):
        print(f"Downloading Shakespeare dataset to {file_path}...")
        urllib.request.urlretrieve(url, file_path)
        print("Download complete!")
    
    return file_path

