# GPT-2 from Scratch

A complete implementation of GPT-2 from scratch using PyTorch, with GPU support, training scripts, and a chatbot interface for inference.

## Features

- ✅ Full GPT-2 architecture implementation (transformer blocks, attention, feedforward)
- ✅ GPU support with automatic device detection
- ✅ Training script with checkpointing and validation
- ✅ Interactive chatbot interface for inference
- ✅ Flexible tokenizer (tiktoken or simple character-level)
- ✅ Configurable model size and hyperparameters

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. For GPU support, make sure you have CUDA installed and PyTorch with CUDA support:
```bash
# Check if CUDA is available
python -c "import torch; print(torch.cuda.is_available())"
```

## Quick Start

### 1. Training

Train the model on your own text data:

```bash
python train.py --data_path your_data.txt --batch_size 64 --max_epochs 10
```

Or use the default Shakespeare dataset:

```bash
python train.py --batch_size 64 --max_epochs 10
```

**Training with GPU:**
The script automatically detects and uses GPU if available. To force CPU:
```bash
python train.py --device cpu
```

**Training Parameters:**
- `--data_path`: Path to your training text file (optional, downloads Shakespeare if not provided)
- `--batch_size`: Batch size (default: 64)
- `--block_size`: Context length (default: 256)
- `--n_layer`: Number of transformer layers (default: 6)
- `--n_head`: Number of attention heads (default: 6)
- `--n_embd`: Embedding dimension (default: 384)
- `--learning_rate`: Learning rate (default: 3e-4)
- `--max_epochs`: Number of training epochs (default: 10)
- `--checkpoint_dir`: Directory to save checkpoints (default: 'checkpoints')
- `--use_tiktoken`: Use OpenAI's tiktoken tokenizer (recommended)

**Example - Larger Model:**
```bash
python train.py \
    --n_layer 12 \
    --n_head 12 \
    --n_embd 768 \
    --block_size 512 \
    --batch_size 32 \
    --max_epochs 20 \
    --use_tiktoken
```

### 2. Inference / Chatbot

Run the interactive chatbot:

```bash
python chatbot.py --checkpoint checkpoints/checkpoint_epoch_10.pt
```

**Chatbot Parameters:**
- `--checkpoint`: Path to model checkpoint (required)
- `--tokenizer`: Path to tokenizer file (if using custom tokenizer)
- `--temperature`: Sampling temperature, 0.1-2.0 (default: 0.8, higher = more creative)
- `--top_k`: Top-k sampling (default: 50)
- `--max_new_tokens`: Maximum tokens to generate (default: 150)
- `--device`: Device to use (cuda, cpu, or auto)

**Example:**
```bash
python chatbot.py \
    --checkpoint checkpoints/checkpoint_epoch_10.pt \
    --temperature 0.9 \
    --max_new_tokens 200
```

## Project Structure

```
train_gpt_2/
├── model.py          # GPT-2 model architecture
├── tokenizer.py      # Tokenizer implementation
├── data_utils.py     # Data loading utilities
├── train.py          # Training script
├── chatbot.py        # Chatbot inference interface
├── requirements.txt  # Python dependencies
└── README.md         # This file
```

## Model Architecture

The implementation includes:

- **CausalSelfAttention**: Multi-head causal self-attention
- **MLP**: Feedforward network with GELU activation
- **Block**: Transformer block (attention + feedforward with residual connections)
- **GPT2**: Full model with token/position embeddings and language modeling head

## Training Tips

1. **Start Small**: Begin with smaller models (n_layer=6, n_embd=384) to test your setup
2. **GPU Memory**: Reduce batch_size or block_size if you run out of GPU memory
3. **Learning Rate**: 3e-4 is a good starting point, adjust based on loss curves
4. **Checkpoints**: Models are saved automatically during training - you can resume with `--resume_from`
5. **Data**: More data = better results. Aim for at least 1MB of text for meaningful training

## Resuming Training

To resume from a checkpoint:

```bash
python train.py \
    --resume_from checkpoints/checkpoint_iter_5000.pt \
    --max_epochs 20
```

## Model Sizes

Approximate parameter counts for different configurations:

- Small: n_layer=6, n_head=6, n_embd=384 → ~10M parameters
- Medium: n_layer=12, n_head=12, n_embd=768 → ~85M parameters
- Large: n_layer=24, n_head=16, n_embd=1024 → ~350M parameters

## Troubleshooting

**Out of Memory (OOM) errors:**
- Reduce `--batch_size`
- Reduce `--block_size`
- Use gradient accumulation (modify train.py)

**Slow training:**
- Ensure GPU is being used: check device output in training logs
- Increase `--batch_size` if memory allows
- Use mixed precision training (add to train.py)

**Poor generation quality:**
- Train for more epochs
- Use more training data
- Increase model size
- Adjust temperature and top_k in chatbot

## License

This is an educational implementation. GPT-2 architecture is based on OpenAI's paper "Language Models are Unsupervised Multitask Learners".

