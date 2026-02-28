"""
Chatbot interface for GPT-2 inference
"""
import torch
import argparse
import os
from model import GPT2
from tokenizer import GPT2Tokenizer


class ChatBot:
    """Simple chatbot using GPT-2"""
    
    def __init__(self, model, tokenizer, device, temperature=0.8, top_k=50):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.temperature = temperature
        self.top_k = top_k
        self.model.eval()
    
    def generate(self, prompt, max_new_tokens=100):
        """Generate text from a prompt"""
        # Encode prompt
        tokens = self.tokenizer.encode(prompt)
        idx = torch.tensor([tokens], dtype=torch.long, device=self.device)
        
        # Generate
        with torch.no_grad():
            idx = self.model.generate(
                idx,
                max_new_tokens=max_new_tokens,
                temperature=self.temperature,
                top_k=self.top_k
            )
        
        # Decode
        generated_tokens = idx[0].cpu().tolist()
        # Only return the newly generated part
        new_tokens = generated_tokens[len(tokens):]
        generated_text = self.tokenizer.decode(new_tokens)
        
        return generated_text
    
    def chat(self, user_input, max_new_tokens=100):
        """Chat interface - generates response to user input"""
        # Format as conversation
        prompt = f"User: {user_input}\nAssistant:"
        response = self.generate(prompt, max_new_tokens=max_new_tokens)
        return response.strip()


def load_model(checkpoint_path, tokenizer_path=None, device='auto', **model_kwargs):
    """Load trained model from checkpoint"""
    if device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device)
    
    print(f"Loading model from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Get model config from checkpoint or use defaults
    if 'model_config' in checkpoint:
        config = checkpoint['model_config']
        print(f"Loaded model config from checkpoint: {config}")
    else:
        # Use provided kwargs or defaults
        if model_kwargs:
            config = model_kwargs
            print(f"Using provided model config: {config}")
        else:
            # Default small model config
            config = {
                'n_layer': 6,
                'n_head': 6,
                'n_embd': 384,
                'block_size': 256,
            }
            print(f"Warning: No model config found. Using defaults: {config}")
    
    # Initialize tokenizer
    tokenizer = GPT2Tokenizer(use_tiktoken=True)
    if tokenizer_path and os.path.exists(tokenizer_path):
        tokenizer.load(tokenizer_path)
    elif not tokenizer.use_tiktoken:
        print("Warning: Tokenizer not found. Using tiktoken.")
        tokenizer = GPT2Tokenizer(use_tiktoken=True)
    
    # Initialize model
    # Extract vocab_size separately if it's in config
    vocab_size = config.pop('vocab_size', tokenizer.vocab_size)
    model = GPT2(
        vocab_size=vocab_size,
        **config
    )
    
    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    return model, tokenizer, device


def interactive_chat(checkpoint_path, tokenizer_path=None, device='auto', 
                    temperature=0.8, top_k=50, max_new_tokens=150, **model_kwargs):
    """Interactive chatbot interface"""
    
    print("Loading model...")
    model, tokenizer, device = load_model(checkpoint_path, tokenizer_path, device, **model_kwargs)
    
    print(f"Model loaded on {device}")
    print("=" * 60)
    print("GPT-2 Chatbot")
    print("Type 'quit' or 'exit' to end the conversation")
    print("Type 'clear' to clear the conversation history")
    print("=" * 60)
    
    chatbot = ChatBot(model, tokenizer, device, temperature=temperature, top_k=top_k)
    conversation_history = []
    
    while True:
        try:
            user_input = input("\nYou: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if user_input.lower() == 'clear':
                conversation_history = []
                print("Conversation history cleared.")
                continue
            
            # Add to history
            conversation_history.append(f"User: {user_input}")
            
            # Build context from history (last 3 exchanges)
            context = "\n".join(conversation_history[-6:]) + "\nAssistant:"
            
            # Generate response
            print("Assistant: ", end='', flush=True)
            response = chatbot.generate(context, max_new_tokens=max_new_tokens)
            print(response)
            
            # Add response to history
            conversation_history.append(f"Assistant: {response}")
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")
            import traceback
            traceback.print_exc()


def main():
    parser = argparse.ArgumentParser(description='GPT-2 Chatbot')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--tokenizer', type=str, default=None,
                        help='Path to tokenizer (if using custom tokenizer)')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device to use (cuda, cpu, or auto)')
    parser.add_argument('--temperature', type=float, default=0.8,
                        help='Sampling temperature (higher = more creative)')
    parser.add_argument('--top_k', type=int, default=50,
                        help='Top-k sampling')
    parser.add_argument('--max_new_tokens', type=int, default=150,
                        help='Maximum number of tokens to generate')
    
    # Model config (if not in checkpoint)
    parser.add_argument('--n_layer', type=int, default=6)
    parser.add_argument('--n_head', type=int, default=6)
    parser.add_argument('--n_embd', type=int, default=384)
    parser.add_argument('--block_size', type=int, default=256)
    
    args = parser.parse_args()
    
    model_kwargs = {
        'n_layer': args.n_layer,
        'n_head': args.n_head,
        'n_embd': args.n_embd,
        'block_size': args.block_size,
    }
    
    interactive_chat(
        args.checkpoint,
        args.tokenizer,
        args.device,
        args.temperature,
        args.top_k,
        args.max_new_tokens,
        **model_kwargs
    )


if __name__ == '__main__':
    main()

