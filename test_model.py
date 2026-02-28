"""
Quick test script to verify the model works
"""
import torch
from model import GPT2
from tokenizer import GPT2Tokenizer

def test_model():
    """Test that the model can be created and run"""
    print("Testing GPT-2 model...")
    
    # Create tokenizer
    tokenizer = GPT2Tokenizer(use_tiktoken=True)
    print(f"Tokenizer vocab size: {tokenizer.vocab_size}")
    
    # Create small model
    model = GPT2(
        vocab_size=tokenizer.vocab_size,
        n_embd=128,
        n_layer=2,
        n_head=2,
        block_size=64,
    )
    
    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")
    
    # Test forward pass
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    model = model.to(device)
    
    # Create dummy input
    text = "Hello, this is a test."
    tokens = tokenizer.encode(text)
    idx = torch.tensor([tokens[:10]], dtype=torch.long, device=device)  # Truncate to 10 tokens
    
    # Forward pass
    logits, loss = model(idx, idx)
    print(f"Forward pass successful! Logits shape: {logits.shape}, Loss: {loss.item():.4f}")
    
    # Test generation
    print("\nTesting generation...")
    model.eval()
    with torch.no_grad():
        generated = model.generate(idx, max_new_tokens=20, temperature=1.0)
        generated_tokens = generated[0].cpu().tolist()
        generated_text = tokenizer.decode(generated_tokens)
        print(f"Generated text: {generated_text}")
    
    print("\n✅ All tests passed!")

if __name__ == '__main__':
    test_model()

