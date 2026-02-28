"""
Training script for GPT-2
"""
import torch
import torch.nn as nn
from torch.optim import AdamW
import os
import argparse
from tqdm import tqdm
import math

from model import GPT2
from tokenizer import GPT2Tokenizer
from data_utils import get_dataloader, load_text_file, download_shakespeare


def train(
    model,
    train_loader,
    val_loader,
    device,
    learning_rate=3e-4,
    max_epochs=10,
    eval_interval=500,
    eval_iters=200,
    checkpoint_dir='checkpoints',
    resume_from=None,
    model_config=None
):
    """Train the GPT-2 model"""
    
    # Create checkpoint directory
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Store model config
    if model_config is None:
        # Extract config from model
        model_config = {
            'vocab_size': model.wte.num_embeddings,
            'n_embd': model.wte.embedding_dim,
            'n_layer': len(model.blocks),
            'n_head': model.blocks[0].attn.n_head,
            'block_size': model.block_size,
        }
    
    # Optimizer
    optimizer = AdamW(model.parameters(), lr=learning_rate)
    
    # Learning rate scheduler (cosine annealing)
    def get_lr(it):
        if it < warmup_iters:
            return learning_rate * it / warmup_iters
        if it > lr_decay_iters:
            return min_lr
        decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return min_lr + coeff * (learning_rate - min_lr)
    
    warmup_iters = 100
    lr_decay_iters = max_epochs * len(train_loader)
    min_lr = learning_rate / 10
    
    # Resume from checkpoint if specified
    start_iter = 0
    if resume_from and os.path.exists(resume_from):
        print(f"Resuming from checkpoint: {resume_from}")
        checkpoint = torch.load(resume_from, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_iter = checkpoint.get('iter', 0)
    
    model.train()
    iter_num = start_iter
    
    for epoch in range(max_epochs):
        print(f"\n=== Epoch {epoch + 1}/{max_epochs} ===")
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}")
        for batch_idx, (x, y) in enumerate(pbar):
            iter_num += 1
            
            # Move to device
            x, y = x.to(device), y.to(device)
            
            # Forward pass
            logits, loss = model(x, y)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            
            optimizer.step()
            
            # Update learning rate
            lr = get_lr(iter_num)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
            
            # Update progress bar
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'lr': f'{lr:.2e}'})
            
            # Evaluation
            if iter_num % eval_interval == 0:
                val_loss = evaluate(model, val_loader, device, eval_iters)
                print(f"\nIter {iter_num}: Train Loss = {loss.item():.4f}, Val Loss = {val_loss:.4f}")
                
                # Save checkpoint
                checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_iter_{iter_num}.pt')
                torch.save({
                    'iter': iter_num,
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': val_loss,
                    'model_config': model_config,
                }, checkpoint_path)
                print(f"Checkpoint saved: {checkpoint_path}")
                
                model.train()
        
        # Save epoch checkpoint
        epoch_checkpoint = os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch + 1}.pt')
        torch.save({
            'iter': iter_num,
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'model_config': model_config,
        }, epoch_checkpoint)
        print(f"Epoch checkpoint saved: {epoch_checkpoint}")


@torch.no_grad()
def evaluate(model, val_loader, device, eval_iters=200):
    """Evaluate the model on validation set"""
    model.eval()
    losses = []
    
    for i, (x, y) in enumerate(val_loader):
        if i >= eval_iters:
            break
        
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        losses.append(loss.item())
    
    return sum(losses) / len(losses)


def main():
    parser = argparse.ArgumentParser(description='Train GPT-2 from scratch')
    parser.add_argument('--data_path', type=str, default=None,
                        help='Path to training text file')
    parser.add_argument('--block_size', type=int, default=256,
                        help='Context length')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size')
    parser.add_argument('--n_layer', type=int, default=6,
                        help='Number of transformer layers')
    parser.add_argument('--n_head', type=int, default=6,
                        help='Number of attention heads')
    parser.add_argument('--n_embd', type=int, default=384,
                        help='Embedding dimension')
    parser.add_argument('--learning_rate', type=float, default=3e-4,
                        help='Learning rate')
    parser.add_argument('--max_epochs', type=int, default=10,
                        help='Maximum number of epochs')
    parser.add_argument('--eval_interval', type=int, default=500,
                        help='Evaluate every N iterations')
    parser.add_argument('--eval_iters', type=int, default=200,
                        help='Number of iterations for evaluation')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--resume_from', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--use_tiktoken', action='store_true',
                        help='Use tiktoken tokenizer (requires tiktoken package)')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device to use (cuda, cpu, or auto)')
    
    args = parser.parse_args()
    
    # Device setup
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
    
    # Load data
    if args.data_path is None:
        print("No data path provided. Downloading Shakespeare dataset...")
        args.data_path = download_shakespeare()
    
    print(f"Loading data from: {args.data_path}")
    text = load_text_file(args.data_path)
    print(f"Dataset size: {len(text):,} characters")
    
    # Initialize tokenizer
    print("Initializing tokenizer...")
    tokenizer = GPT2Tokenizer(use_tiktoken=args.use_tiktoken)
    
    if not args.use_tiktoken or not tokenizer.use_tiktoken:
        print("Training tokenizer on dataset...")
        tokenizer.train(text)
        tokenizer.save('tokenizer.pkl')
        print(f"Tokenizer vocab size: {tokenizer.vocab_size}")
    else:
        print(f"Using tiktoken tokenizer (vocab size: {tokenizer.vocab_size})")
    
    # Split data into train/val
    split_idx = int(len(text) * 0.9)
    train_text = text[:split_idx]
    val_text = text[split_idx:]
    
    # Create data loaders
    print("Creating data loaders...")
    train_loader = get_dataloader(
        train_text, tokenizer, args.block_size, args.batch_size, shuffle=True
    )
    val_loader = get_dataloader(
        val_text, tokenizer, args.block_size, args.batch_size, shuffle=False
    )
    
    # Initialize model
    print("Initializing model...")
    model = GPT2(
        vocab_size=tokenizer.vocab_size,
        n_embd=args.n_embd,
        n_layer=args.n_layer,
        n_head=args.n_head,
        block_size=args.block_size,
    )
    
    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,} ({n_params/1e6:.2f}M)")
    
    # Move model to device
    model = model.to(device)
    
    # Model config for checkpoint saving
    model_config = {
        'vocab_size': tokenizer.vocab_size,
        'n_embd': args.n_embd,
        'n_layer': args.n_layer,
        'n_head': args.n_head,
        'block_size': args.block_size,
    }
    
    # Train
    print("\nStarting training...")
    train(
        model,
        train_loader,
        val_loader,
        device,
        learning_rate=args.learning_rate,
        max_epochs=args.max_epochs,
        eval_interval=args.eval_interval,
        eval_iters=args.eval_iters,
        checkpoint_dir=args.checkpoint_dir,
        resume_from=args.resume_from,
        model_config=model_config
    )
    
    print("\nTraining complete!")
    print(f"Final model saved in: {args.checkpoint_dir}")


if __name__ == '__main__':
    main()

