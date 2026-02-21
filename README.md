# micro-gpt

`micro-gpt.py` is an incredibly minimalist, dependency-free implementation of a Generative Pre-trained Transformer (GPT), written entirely in pure Python. It stands at about 200 lines of code and includes data fetching, tokenization, an autograd engine, a neural network, a training loop with the Adam optimizer, and inference.

## Prerequisites

- **Python 3.x**: This code runs completely on pure Python. No external dependencies like PyTorch, NumPy, or TensorFlow are needed.

## Quick Start (One-Liners)

If you already have `input.txt` ready, here are the quickest ways to run each version:

**Run the Python version:**
```bash
cd python
time python micro-gpt.py
```

**Run the Rust version (Mono-CPU Standard):**
```bash
cd rust-mono
rustc micro-gpt.rs -o micro-gpt-rust && time ./micro-gpt-rust
```

**Run the Rust version (Mono-CPU Optimized for Speed):**
```bash
cd rust-mono
rustc -O micro-gpt.rs -o micro-gpt-rust-optimized && time ./micro-gpt-rust-optimized
```

**Run the Rust version (Multi-CPU Optimized):**
```bash
cd rust-multi
time cargo run --release
```

**Run the Rust version (Multi-CPU + SIMD/BLAS Optimized):**
```bash
cd rust-multi-opti
time cargo run --release
```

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

### Python Version
- **`Value` Class**: A tiny autograd engine implementation. It builds a computation graph dynamically.
- **`gpt` Function**: Defines the full transformer architecture including RMSNorm, Multi-Head Self-Attention, and the MLP block.
- **Adam Optimizer**: A manual loop calculating running averages of gradients and updating parameters to minimize the loss.

### Rust Version (`micro-gpt.rs`)
The Rust version is designed to be a 1:1 translation of the Python logic while remaining brutally dependency-free (not even utilizing Cargo).
- **Custom PRNG (Random Number Generator)**: Implements its own random number generator (`Rng` struct based on a simple linear congruential generator) and Gaussian distribution algorithms since the `rand` crate is not used.
- **Reference Counted Autograd Engine**: The `Value` struct uses `Rc<RefCell<ValueInner>>` to allow multiple nodes in the neural network to share ownership and safely mutate `data` and `grad` backward through the computation graph.
- **Memory Management**: Vectors (`Vec`) are heavily used to mimic Python's dynamic lists while keeping the strict type safety of Rust.
- **Optimization**: Compiling with the `-O` flag enables aggressive compiler optimizations, making the Rust version significantly faster than the pure Python implementation during training.

### Optimized Rust Versions (`rust-multi` and `rust-multi-opti`)
To push the absolute mathematical limits of the CPU, this project includes two heavily refactored Cargo-based versions:
- **`rust-multi` (Lock-Free Data Parallelism)**: Uses the `rayon` crate for multithreading. Instead of forcing all CPU cores to spin waiting for ATOMIC locks on a single shared `Value` graph, it spawns `N` perfectly independent neural network graph copies (one for each 12 of the CPU cores). This lock-free map-reduce gradient scaling processes parallel batches of documents simultaneously, boosting throughput astronomically.
- **`rust-multi-opti` (Hardware Vectorization)**: The ultimate form of the codebase. It abandons the bloated scalar `Value` node-graph entirely, converting all `f64` mathematical operations down to memory-efficient `f32` precision. It introduces a `Tensor` struct built natively on `ndarray`. Finally, it utilizes a custom `build.rs` to reach directly into the OS user-space and manually invoke the C compiler linker against `libopenblas-dev`, forcing the CPU to aggressively map matrix multiplications onto high-speed AVX/SIMD vector pipelines rather than using generic branching math.

## Performance Comparison

Here are the benchmarking results running the model for `1000` steps on a standard modern laptop (*Intel Core i7-9850H 12-thread CPU @ 2.60GHz, 32GB RAM, NVIDIA GTX 1650 Max-Q, Linux SSD*):

| Language & Compilation | Total Docs Processed | Wall Time | Throughput |
| :--- | :--- | :--- | :--- |
| **Pure Python** (`python micro-gpt.py`) | 1000 docs | ~186 seconds | ~5 docs/sec |
| **Rust (Unoptimized)** (`rustc micro-gpt.rs`) | 1000 docs | ~116 seconds | ~8 docs/sec |
| **Rust (Optimized Mono-CPU)** (`rustc -O micro-gpt.rs`) | 1000 docs | ~39 seconds | ~25 docs/sec |
| **Rust (Multi-CPU Lock-Free)** (`cd rust-multi && cargo run --release`) | 12,000 docs | ~97 seconds | ~123 docs/sec |
| **Rust (Multi-CPU + SIMD/BLAS)** (`cd rust-multi-opti && cargo run --release`) | **12,000 docs** | ~2.2 seconds | **~5,350 docs/sec** |
| **Rust (Multi-CPU + Tied Algorithmic)** (`cd rust-multi-opti-tied && cargo run --release`) | **12,000 docs** | ~2.5 seconds | **~4,800 docs/sec** |
| **Rust (Multi-CPU + Flash Algorithmic)** (`cd rust-multi-opti-flash && cargo run --release`) | **12,000 docs** | ~2.75 seconds | **~4,360 docs/sec** |

*Note: The Multi-CPU Rust version uses a true Lock-Free, Data-Parallel design. Instead of sharing a single PyTorch-like `Value` graph with expensive atomic locks, it spawns `N` perfectly independent neural network graph copies (one for each of your CPU cores). This achieves massive throughput scaling, processing a batch of documents in parallel rather than isolated tokens.*

> [!NOTE] 
> **The CPU Limits: Why did Algorithmic Optimizations regress speed?** 
> *Weight Tying*: Dropped 432 parameters mathematically, but regressed execution wall-time to ~2.5s. Removing the core `lm_head` dense `Array2` buffer forced the Rust graph compiler to dismantle a hyper-optimized OpenBLAS matrix calculation locally into a disjointed scalar `for` loop mapping the layout token by token. 
> *Flash Attention (1D)*: Dropped three sequential RAM mapping passes into a single memory-cached block calculation, but regressed execution wall-time to ~2.6s. Modern CPUs auto-vectorize simple repetitive instructions natively into SIMD hardware logic bounds (the exact thing C-compilers optimize). By implementing a Flash-style caching dependency state (`m_prev`, `l_prev`), we shattered the LLVM's capability to auto-vectorize the `.exp()` arrays!
> 
> This beautifully highlights the paradox of performance tuning: **Algorithmic tricks designed to rescue GPU VRAM Bottlenecks (Flash Attention / Weight Tying) will actively *slow down* CPU pipelines if they break data contiguity and auto-vectorization.** CPU limits are bound by branch prediction and contiguous BLAS buffers, not absolute parameter counts!
