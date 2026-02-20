# micro-gpt

`micro-gpt.py` is an incredibly minimalist, dependency-free implementation of a Generative Pre-trained Transformer (GPT), written entirely in pure Python. It stands at about 200 lines of code and includes data fetching, tokenization, an autograd engine, a neural network, a training loop with the Adam optimizer, and inference.

## Prerequisites

- **Python 3.x**: This code runs completely on pure Python. No external dependencies like PyTorch, NumPy, or TensorFlow are needed.

## Setup & Running

It is incredibly simple to run. You just execute the Python script.

### Step 1: Run the Python Script

Open your terminal, navigate to the directory containing `micro-gpt.py`, and run:

```bash
python micro-gpt.py
```

### Or: Core Engine translated in Rust

If you prefer systems programming, there is a **pure Rust, dependency-free** version inside `micro-gpt.rs`. It does exactly the same thing but with a custom Autograd engine built on `Rc<RefCell<...>>` and a custom random number generator (no need for the `rand` crate or a `Cargo.toml` file!). 

You can run the standalone Rust script natively (using `-O` to enable heavy optimizations for speed):

```bash
rustc -O micro-gpt.rs -o micro-gpt-rust
./micro-gpt-rust
```

### Step 2: What Happens When You Run It

1. **Data Downloading**: On the very first run, if `input.txt` does not exist in the same directory, it will automatically download a dataset of names (approx. 32,000 names from Andrej Karpathy's `makemore` repository) and save it as `input.txt`.
2. **Initialization**: It creates the tokenizer and initializes the weights of a tiny 1-layer, 4-attention-head Transformer model.
3. **Training**: It will begin training for `1000` steps. You will see output like this updating the loss:
   ```text
   vocab size: 28
   num params: 4528
   step  100 / 1000 | loss 3.1234
   ```
   *Note: Since this runs purely in standard Python with custom autograd without C-level optimizations, it will be slow per step.*
4. **Inference**: Once the 1000 steps are complete, it will sample 20 hallucinated "names" and print them out to the console:
   ```text
   --- inference (new, hallucinated names) ---
   sample  1: a
   sample  2: emnile
   ...
   ```

## Customizing and Experimenting

Because the code is fully contained in one file, it is ideal for experimentation and learning.

### Changing the Dataset

By default, it uses a list of names. If you want to train it on your own text:
1. Create a file named `input.txt` in the same directory.
2. Put your text inside `input.txt`. For a small model like this, line-based short text (like lists of names, cities, or brief quotes) works better. Ensure that there is at least one blank line or multiple lines.

### Tweaking the Model architecture

Inside `micro-gpt.py`, you can modify these hyperparameters (around line 75):

```python
n_layer = 1     # depth of the transformer (increase for more complexity, but much slower training)
n_embd = 16     # width of the network (embedding dimension)
block_size = 16 # maximum context length (how many characters it looks back)
n_head = 4      # number of attention heads
```

### Adjusting Training

You can modify the optimizer or the length of training (around line 147):

```python
learning_rate = 0.01 
num_steps = 1000 # Increase this (e.g., 5000) for better results, but it will take much longer!
```

### Changing Inference Creativity

During inference (bottom of the file), the `temperature` variable controls how "random" the output is:

```python
temperature = 0.5 # 0.1 makes it very strict/repetitive, 1.0 makes it highly chaotic
```
Change this value and run the script again to observe different output behaviors.

## Under the Hood Highlights

- **`Value` Class**: A tiny autograd engine implementation (lines 30-73). It builds a computation graph dynamically.
- **`gpt` Function**: Defines the full transformer architecture including RMSNorm, Multi-Head Self-Attention, and the MLP block.
- **Adam Optimizer**: A manual loop calculating running averages of gradients and updating parameters to minimize the loss.
