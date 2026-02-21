use ndarray::prelude::*;
use rayon::prelude::*;
use std::cell::RefCell;
use std::collections::HashSet;
use std::f32;
use std::fs;
use std::rc::Rc;

// --- 1. Utilities (Random Number Generation) ---
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Rng { state: seed }
    }
    fn next_u32(&mut self) -> u32 {
        self.state = self.state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.state >> 32) as u32
    }
    fn random(&mut self) -> f32 {
        self.next_u32() as f32 / 4294967296.0
    }
    fn gauss(&mut self, mu: f32, sigma: f32) -> f32 {
        let mut u = self.random();
        while u == 0.0 {
            u = self.random();
        }
        let v = self.random();
        let z = (-2.0 * u.ln()).sqrt() * (2.0 * std::f32::consts::PI * v).cos();
        mu + z * sigma
    }
    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u32() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
    fn choices(&mut self, weights: &[f32]) -> usize {
        let total: f32 = weights.iter().sum();
        let mut r = self.random() * total;
        for (i, &w) in weights.iter().enumerate() {
            r -= w;
            if r <= 0.0 {
                return i;
            }
        }
        weights.len() - 1
    }
}

// --- 2. Macro-Node Autograd Engine (Matrix/Vector Graph) ---
#[derive(Clone)]
enum Data {
    Scalar(f32),
    Vector(Array1<f32>),
    Matrix(Array2<f32>),
}

#[derive(Clone)]
struct Tensor(Rc<RefCell<TensorInner>>);

struct TensorInner {
    data: Data,
    grad: Data,
    children: Vec<Tensor>,
    backward_fn: Option<Rc<dyn Fn(&mut TensorInner, &[Tensor])>>,
}

impl Tensor {
    // Basic Constructors
    fn new_matrix(arr: Array2<f32>) -> Self {
        let grad = Array2::zeros(arr.raw_dim());
        Tensor(Rc::new(RefCell::new(TensorInner {
            data: Data::Matrix(arr),
            grad: Data::Matrix(grad),
            children: vec![],
            backward_fn: None,
        })))
    }
    fn new_vector(arr: Array1<f32>) -> Self {
        let grad = Array1::zeros(arr.raw_dim());
        Tensor(Rc::new(RefCell::new(TensorInner {
            data: Data::Vector(arr),
            grad: Data::Vector(grad),
            children: vec![],
            backward_fn: None,
        })))
    }

    // Graph Building Factory Functions
    fn as_vector(&self) -> Array1<f32> {
        if let Data::Vector(v) = &self.0.borrow().data { v.clone() } else { panic!("Not a vector") }
    }
    fn as_scalar(&self) -> f32 {
        if let Data::Scalar(s) = &self.0.borrow().data { *s } else { panic!("Not a scalar") }
    }
    
    fn add_grad(&self, grad_update: Data) {
        let mut inner = self.0.borrow_mut();
        match (&mut inner.grad, grad_update) {
            (Data::Scalar(g), Data::Scalar(u)) => *g += u,
            (Data::Vector(g), Data::Vector(u)) => g.scaled_add(1.0, &u),
            (Data::Matrix(g), Data::Matrix(u)) => g.scaled_add(1.0, &u),
            _ => panic!("Gradient shape mismatch"),
        }
    }

    fn add(a: &Tensor, b: &Tensor) -> Self {
        let res = a.as_vector() + b.as_vector();
        Tensor(Rc::new(RefCell::new(TensorInner {
            data: Data::Vector(res.clone()),
            grad: Data::Vector(Array1::zeros(res.raw_dim())),
            children: vec![a.clone(), b.clone()],
            backward_fn: Some(Rc::new(move |inner, children| {
                let grad = if let Data::Vector(g) = &inner.grad { g.clone() } else { panic!() };
                children[0].add_grad(Data::Vector(grad.clone()));
                children[1].add_grad(Data::Vector(grad));
            })),
        })))
    }

    fn matmul(w: &Tensor, x: &Tensor) -> Self {
        let mw = if let Data::Matrix(m) = &w.0.borrow().data { m.clone() } else { panic!() };
        let vx = x.as_vector();
        let res = mw.dot(&vx);
        
        Tensor(Rc::new(RefCell::new(TensorInner {
            data: Data::Vector(res.clone()),
            grad: Data::Vector(Array1::zeros(res.raw_dim())),
            children: vec![w.clone(), x.clone()],
            backward_fn: Some(Rc::new(move |inner, children| {
                let grad = if let Data::Vector(g) = &inner.grad { g.clone() } else { panic!() };
                let mw = if let Data::Matrix(m) = &children[0].0.borrow().data { m.clone() } else { panic!() };
                let vx = children[1].as_vector();
                
                // x.grad += W^T * grad
                let dx = mw.t().dot(&grad);
                children[1].add_grad(Data::Vector(dx));
                
                // W.grad += outer(grad, x)
                let mut dw = Array2::zeros(mw.raw_dim());
                // fast outer product into empty dw
                for i in 0..grad.len() {
                    let g_i = grad[i];
                    for j in 0..vx.len() {
                        dw[[i, j]] = g_i * vx[j];
                    }
                }
                children[0].add_grad(Data::Matrix(dw));
            })),
        })))
    }

    fn rmsnorm(x: &Tensor) -> Self {
        let vx = x.as_vector();
        let n = vx.len() as f32;
        let mut sum_sq = 0.0;
        for &val in vx.iter() { sum_sq += val * val; }
        let ms = sum_sq / n;
        let scale = (ms + 1e-5).powf(-0.5);
        let res = &vx * scale;
        
        Tensor(Rc::new(RefCell::new(TensorInner {
            data: Data::Vector(res.clone()),
            grad: Data::Vector(Array1::zeros(res.raw_dim())),
            children: vec![x.clone()],
            backward_fn: Some(Rc::new(move |inner, children| {
                let grad = if let Data::Vector(g) = &inner.grad { g.clone() } else { panic!() };
                let vx = children[0].as_vector();
                let scale3 = scale * scale * scale;
                
                let sum_dy_x = grad.dot(&vx);
                let mut dx = Array1::zeros(vx.raw_dim());
                for i in 0..vx.len() {
                    dx[i] = grad[i] * scale - vx[i] * (1.0 / n) * scale3 * sum_dy_x;
                }
                children[0].add_grad(Data::Vector(dx));
            })),
        })))
    }

    fn relu(x: &Tensor) -> Self {
        let vx = x.as_vector();
        let res = vx.mapv(|v| if v > 0.0 { v } else { 0.0 });
        Tensor(Rc::new(RefCell::new(TensorInner {
            data: Data::Vector(res.clone()),
            grad: Data::Vector(Array1::zeros(res.raw_dim())),
            children: vec![x.clone()],
            backward_fn: Some(Rc::new(move |inner, children| {
                let grad = if let Data::Vector(g) = &inner.grad { g.clone() } else { panic!() };
                let vx = children[0].as_vector();
                let mut dx = Array1::zeros(vx.raw_dim());
                for i in 0..vx.len() {
                    dx[i] = if vx[i] > 0.0 { grad[i] } else { 0.0 };
                }
                children[0].add_grad(Data::Vector(dx));
            })),
        })))
    }

    fn slice_vector(x: &Tensor, start: usize, len: usize) -> Self {
        let vx = x.as_vector();
        let res = vx.slice(s![start..start+len]).to_owned();
        Tensor(Rc::new(RefCell::new(TensorInner {
            data: Data::Vector(res.clone()),
            grad: Data::Vector(Array1::zeros(res.raw_dim())),
            children: vec![x.clone()],
            backward_fn: Some(Rc::new(move |inner, children| {
                let grad = if let Data::Vector(g) = &inner.grad { g.clone() } else { panic!() };
                let full_len = children[0].as_vector().len();
                let mut dx = Array1::zeros(full_len);
                for i in 0..len {
                    dx[start + i] = grad[i];
                }
                children[0].add_grad(Data::Vector(dx));
            })),
        })))
    }

    fn concat_vectors(vectors: &[Tensor]) -> Self {
        let len = vectors.len();
        let dim = vectors[0].as_vector().len();
        let mut arr = Array1::zeros(len * dim);
        for (i, v) in vectors.iter().enumerate() {
            let vv = v.as_vector();
            for j in 0..dim {
                arr[i * dim + j] = vv[j];
            }
        }
        Tensor(Rc::new(RefCell::new(TensorInner {
            data: Data::Vector(arr.clone()),
            grad: Data::Vector(Array1::zeros(arr.raw_dim())),
            children: vectors.to_vec(),
            backward_fn: Some(Rc::new(move |inner, children| {
                let grad = if let Data::Vector(g) = &inner.grad { g.clone() } else { panic!() };
                let dim = children[0].as_vector().len();
                for (i, child) in children.iter().enumerate() {
                    let mut dg = Array1::zeros(dim);
                    for j in 0..dim {
                        dg[j] = grad[i * dim + j];
                    }
                    child.add_grad(Data::Vector(dg));
                }
            })),
        })))
    }

    fn attention_forward(q_h: &Tensor, keys_h: &[Tensor], values_h: &[Tensor]) -> Self {
        let head_dim = q_h.as_vector().len();
        let t_len = keys_h.len();
        
        // 1. Logits = (Q . K) / sqrt(d)
        let q_vec = q_h.as_vector();
        let sqrt_d = (head_dim as f32).sqrt();
        let mut logits = Array1::zeros(t_len);
        for i in 0..t_len {
            logits[i] = q_vec.dot(&keys_h[i].as_vector()) / sqrt_d;
        }

        // 2. Softmax
        let max_val = logits.iter().fold(f32::NEG_INFINITY, |a: f32, &b| a.max(b));
        let exps = logits.mapv(|v| (v - max_val).exp());
        let sum_exps = exps.sum();
        let weights = &exps / sum_exps;

        // 3. Output = Weights . V
        let mut out = Array1::zeros(head_dim);
        for i in 0..t_len {
            out.scaled_add(weights[i], &values_h[i].as_vector());
        }

        let mut children = vec![q_h.clone()];
        children.extend(keys_h.iter().cloned());
        children.extend(values_h.iter().cloned());

        Tensor(Rc::new(RefCell::new(TensorInner {
            data: Data::Vector(out.clone()),
            grad: Data::Vector(Array1::zeros(out.raw_dim())),
            children,
            backward_fn: Some(Rc::new(move |inner, children| {
                let grad = if let Data::Vector(g) = &inner.grad { g.clone() } else { panic!() };
                let q_vec = children[0].as_vector();
                
                // Recompute weights
                let mut logits = Array1::zeros(t_len);
                for i in 0..t_len {
                    logits[i] = q_vec.dot(&children[1+i].as_vector()) / sqrt_d;
                }
                let max_val = logits.iter().fold(f32::NEG_INFINITY, |a: f32, &b| a.max(b));
                let exps = logits.mapv(|v| (v - max_val).exp());
                let sum_exps = exps.sum();
                let weights = &exps / sum_exps;
                
                // Backprop step 3: Output = Weights . V
                // d_weights[i] = dot(V[i], grad_out)
                // d_V[i] = weights[i] * grad_out
                let mut d_weights = Array1::zeros(t_len);
                for i in 0..t_len {
                    let v_vec = children[1 + t_len + i].as_vector();
                    d_weights[i] = v_vec.dot(&grad);
                    
                    let mut d_v = Array1::zeros(head_dim);
                    d_v.scaled_add(weights[i], &grad);
                    children[1 + t_len + i].add_grad(Data::Vector(d_v));
                }

                // Backprop step 2: Softmax
                // d_logits = weights * (d_weights - sum(d_weights * weights))
                let sum_dw_w = d_weights.dot(&weights);
                let mut d_logits = Array1::zeros(t_len);
                for i in 0..t_len {
                    d_logits[i] = weights[i] * (d_weights[i] - sum_dw_w);
                }

                // Backprop step 1: Logits = (Q . K) / sqrt(d)
                let mut d_q = Array1::zeros(head_dim);
                for i in 0..t_len {
                    let k_vec = children[1 + i].as_vector();
                    let d_logit_scaled = d_logits[i] / sqrt_d;
                    
                    // d_q += K[i] * d_logit_scaled
                    d_q.scaled_add(d_logit_scaled, &k_vec);
                    
                    // d_k[i] = Q * d_logit_scaled
                    let mut d_k = Array1::zeros(head_dim);
                    d_k.scaled_add(d_logit_scaled, &q_vec);
                    children[1 + i].add_grad(Data::Vector(d_k));
                }
                children[0].add_grad(Data::Vector(d_q));
            })),
        })))
    }

    fn cross_entropy_loss_and_add(&self, target: usize, n: f32) -> Tensor {
        let vx = self.as_vector();
        let max_val = vx.iter().fold(f32::NEG_INFINITY, |a: f32, &b| a.max(b));
        let exps = vx.mapv(|v| (v - max_val).exp());
        let sum_exps = exps.sum();
        let probs = &exps / sum_exps;
        
        let loss_val = -probs[target].ln() / n;
        
        Tensor(Rc::new(RefCell::new(TensorInner {
            data: Data::Scalar(loss_val),
            grad: Data::Scalar(0.0),
            children: vec![self.clone()],
            backward_fn: Some(Rc::new(move |inner, children| {
                let grad = if let Data::Scalar(g) = inner.grad { g } else { panic!() };
                // dx = probs - one_hot(target)
                let mut dx = probs.clone();
                dx[target] -= 1.0;
                dx *= grad / n;
                children[0].add_grad(Data::Vector(dx));
            })),
        })))
    }

    fn sum_scalars(scalars: &[Tensor]) -> Tensor {
        let mut sum = 0.0;
        for s in scalars {
            sum += s.as_scalar();
        }
        Tensor(Rc::new(RefCell::new(TensorInner {
            data: Data::Scalar(sum),
            grad: Data::Scalar(0.0),
            children: scalars.to_vec(),
            backward_fn: Some(Rc::new(move |inner, children| {
                let grad = if let Data::Scalar(g) = inner.grad { g } else { panic!() };
                for child in children {
                    child.add_grad(Data::Scalar(grad));
                }
            })),
        })))
    }

    fn backward(&self) {
        let mut topo = vec![];
        let mut visited = HashSet::new();

        fn build_topo(v: &Tensor, topo: &mut Vec<Tensor>, visited: &mut HashSet<*const TensorInner>) {
            let ptr = v.0.as_ptr() as *const TensorInner;
            if !visited.contains(&ptr) {
                visited.insert(ptr);
                for child in &v.0.borrow().children {
                    build_topo(child, topo, visited);
                }
                topo.push(v.clone());
            }
        }
        build_topo(self, &mut topo, &mut visited);

        if let Data::Scalar(ref mut g) = self.0.borrow_mut().grad {
            *g = 1.0;
        }

        for node in topo.iter().rev() {
            let mut inner = node.0.borrow_mut();
            if let Some(b_fn) = inner.backward_fn.clone() {
                let children = inner.children.clone();
                b_fn(&mut inner, &children);
            }
        }
    }
    fn scale(x: &Tensor, s: f32) -> Self {
        let res = x.as_vector() * s;
        Tensor(Rc::new(RefCell::new(TensorInner {
            data: Data::Vector(res.clone()),
            grad: Data::Vector(Array1::zeros(res.raw_dim())),
            children: vec![x.clone()],
            backward_fn: Some(Rc::new(move |inner, children| {
                let grad = if let Data::Vector(g) = &inner.grad { g.clone() } else { panic!() };
                children[0].add_grad(Data::Vector(grad * s));
            })),
        })))
    }
}

// --- 3. Core GPT Architecture using Tensors ---
struct StateDict {
    wte: Vec<Tensor>,
    wpe: Vec<Tensor>,
    layers: Vec<LayerDict>,
}

struct LayerDict {
    attn_wq: Tensor,
    attn_wk: Tensor,
    attn_wv: Tensor,
    attn_wo: Tensor,
    mlp_fc1: Tensor,
    mlp_fc2: Tensor,
}

fn build_graph(
    params: &[f32],
    n_layer: usize,
    n_embd: usize,
    block_size: usize,
    vocab_size: usize,
) -> (StateDict, Vec<Tensor>) {
    let mut param_leaves = Vec::new();
    let mut offset = 0;

    macro_rules! take_vector { ($size:expr) => { {
        let arr = Array1::from_shape_vec($size, params[offset..offset+$size].to_vec()).unwrap();
        offset += $size; let t = Tensor::new_vector(arr); param_leaves.push(t.clone()); t
    } } }
    macro_rules! take_matrix { ($rows:expr, $cols:expr) => { {
        let arr = Array2::from_shape_vec(($rows, $cols), params[offset..offset+$rows*$cols].to_vec()).unwrap();
        offset += $rows * $cols; let t = Tensor::new_matrix(arr); param_leaves.push(t.clone()); t
    } } }

    let mut wte = Vec::new();
    for _ in 0..vocab_size { wte.push(take_vector!(n_embd)); }
    
    let mut wpe = Vec::new();
    for _ in 0..block_size { wpe.push(take_vector!(n_embd)); }

    // Removed `lm_head` matrix allocation (Weight Tying with `wte`)
    
    let mut layers = Vec::with_capacity(n_layer);
    for _ in 0..n_layer {
        layers.push(LayerDict {
            attn_wq: take_matrix!(n_embd, n_embd),
            attn_wk: take_matrix!(n_embd, n_embd),
            attn_wv: take_matrix!(n_embd, n_embd),
            attn_wo: take_matrix!(n_embd, n_embd),
            mlp_fc1: take_matrix!(4 * n_embd, n_embd),
            mlp_fc2: take_matrix!(n_embd, 4 * n_embd),
        });
    }

    (StateDict { wte, wpe, layers }, param_leaves)
}

fn gpt(
    token_id: usize,
    pos_id: usize,
    state_dict: &StateDict,
    keys: &mut Vec<Vec<Tensor>>,
    values: &mut Vec<Vec<Tensor>>,
    _n_layer: usize,
    n_head: usize,
    head_dim: usize,
) -> Tensor {
    let mut x = Tensor::add(&state_dict.wte[token_id], &state_dict.wpe[pos_id]);
    x = Tensor::rmsnorm(&x);

    for (li, layer) in state_dict.layers.iter().enumerate() {
        let x_residual = x.clone();
        x = Tensor::rmsnorm(&x);
        
        let q = Tensor::matmul(&layer.attn_wq, &x);
        let k = Tensor::matmul(&layer.attn_wk, &x);
        let v = Tensor::matmul(&layer.attn_wv, &x);
        keys[li].push(k.clone());
        values[li].push(v.clone());

        let mut head_outputs = Vec::new();
        for h in 0..n_head {
            let hs = h * head_dim;
            
            let q_h = Tensor::slice_vector(&q, hs, head_dim);
            
            let mut k_h = Vec::new();
            for ki in &keys[li] { k_h.push(Tensor::slice_vector(ki, hs, head_dim)); }
            
            let mut v_h = Vec::new();
            for vi in &values[li] { v_h.push(Tensor::slice_vector(vi, hs, head_dim)); }
            
            let head_out = Tensor::attention_forward(&q_h, &k_h, &v_h);
            head_outputs.push(head_out);
        }
        
        let x_attn = Tensor::concat_vectors(&head_outputs);
        x = Tensor::add(&x_residual, &Tensor::matmul(&layer.attn_wo, &x_attn));

        let x_residual = x.clone();
        x = Tensor::rmsnorm(&x);
        let fc1 = Tensor::relu(&Tensor::matmul(&layer.mlp_fc1, &x));
        x = Tensor::add(&x_residual, &Tensor::matmul(&layer.mlp_fc2, &fc1));
    }

    // Weight Tying: Reconstruct implicitly transposed lm_head from the `wte` word embedding 1D vectors
    let mut lm_head_logits = Array1::zeros(state_dict.wte.len());
    let x_vec = x.as_vector();
    for i in 0..state_dict.wte.len() {
        lm_head_logits[i] = state_dict.wte[i].as_vector().dot(&x_vec);
    }
    
    Tensor(Rc::new(RefCell::new(TensorInner {
        data: Data::Vector(lm_head_logits.clone()),
        grad: Data::Vector(Array1::zeros(lm_head_logits.raw_dim())),
        children: {
            let mut c = state_dict.wte.clone();
            c.push(x.clone());
            c
        },
        backward_fn: Some(Rc::new(move |inner, children| {
            let grad = if let Data::Vector(g) = &inner.grad { g.clone() } else { panic!() };
            let vocab_len = children.len() - 1;
            let x_child = &children[vocab_len];
            let x_vec = x_child.as_vector();
            
            // Calculate gradients for both X and the shared `wte` table concurrently
            let mut d_x = Array1::zeros(x_vec.raw_dim());
            
            for i in 0..vocab_len {
                let g_i = grad[i];
                let wte_i_vec = children[i].as_vector();
                
                // Propagate grad to X: d_x += W_row * grad_i
                d_x.scaled_add(g_i, &wte_i_vec);
                
                // Propagate grad to W: d_W_row += x * grad_i
                let mut d_wte_i = Array1::zeros(wte_i_vec.raw_dim());
                d_wte_i.scaled_add(g_i, &x_vec);
                children[i].add_grad(Data::Vector(d_wte_i));
            }
            
            x_child.add_grad(Data::Vector(d_x));
        })),
    })))
}


// --- 4. Main Execution ---
fn main() {
    let mut rng = Rng::new(42);

    let contents = fs::read_to_string("../input.txt").expect("Could not read ../input.txt");
    let mut docs: Vec<String> = contents
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    rng.shuffle(&mut docs);

    let mut char_set = HashSet::new();
    for d in &docs {
        for ch in d.chars() {
            char_set.insert(ch);
        }
    }
    let mut uchars: Vec<char> = char_set.into_iter().collect();
    uchars.sort();
    let bos = uchars.len();
    let vocab_size = uchars.len() + 1;
    println!("num docs: {}", docs.len());
    println!("vocab size: {}", vocab_size);

    let n_layer = 1;
    let n_embd = 16;
    let block_size = 16;
    let n_head = 4;
    let head_dim = n_embd / n_head;

    // Weight Tying means we don't allocate `vocab_size * n_embd` twice!
    let total_params = vocab_size * n_embd     
        + block_size * n_embd                                   
        + n_layer * ( 
            4 * (n_embd * n_embd)              
            + 4 * n_embd * n_embd              
            + n_embd * 4 * n_embd              
        );
    
    let mut global_params: Vec<f32> = (0..total_params).map(|_| rng.gauss(0.0, 0.08)).collect();
    println!("num params: {}", global_params.len());

    let learning_rate = 0.01;
    let beta1 = 0.85;
    let beta2 = 0.99;
    let eps_adam = 1e-8;
    let mut m = vec![0.0; global_params.len()];
    let mut v = vec![0.0; global_params.len()];

    let num_steps = 1000;
    let batch_size = rayon::current_num_threads(); 

    for step in 0..num_steps {
        let batch_docs: Vec<&String> = (0..batch_size)
            .map(|i| &docs[(step * batch_size + i) % docs.len()])
            .collect();

        // ----------------------------------------------------
        // PARALLEL BATCH EXECUTION (Lock-Free BLAS Vectors)
        // ----------------------------------------------------
        let batch_results: Vec<(Vec<f32>, f32)> = batch_docs.par_iter().map(|doc| {
            let (state_dict, ordered_leaves) = build_graph(&global_params, n_layer, n_embd, block_size, vocab_size);
            
            let mut tokens = vec![bos];
            for ch in doc.chars() {
                tokens.push(uchars.iter().position(|&c| c == ch).unwrap());
            }
            tokens.push(bos);
            let n = usize::min(block_size, tokens.len().saturating_sub(1));

            let mut keys = vec![Vec::new(); n_layer];
            let mut values = vec![Vec::new(); n_layer];
            let mut doc_losses = Vec::new();

            for pos_id in 0..n {
                let token_id = tokens[pos_id];
                let target_id = tokens[pos_id + 1];
                let logits = gpt(
                    token_id, pos_id, &state_dict, &mut keys, &mut values,
                    n_layer, n_head, head_dim
                );
                
                let loss_t = logits.cross_entropy_loss_and_add(target_id, n as f32);
                doc_losses.push(loss_t);
            }

            let total_loss = Tensor::sum_scalars(&doc_losses);
            total_loss.backward();

            // Extract natively formed f32 arrays back to global format seamlessly
            let doc_grads: Vec<f32> = ordered_leaves.iter().flat_map(|leaf| {
                match &leaf.0.borrow().grad {
                    Data::Vector(v) => v.as_slice().unwrap().to_vec(),
                    Data::Matrix(m) => m.as_slice().unwrap().to_vec(),
                    _ => panic!(),
                }
            }).collect();
            
            (doc_grads, total_loss.as_scalar())
        }).collect();

        // Accumulate and step
        let mut avg_grads = vec![0.0; global_params.len()];
        let mut total_loss = 0.0;

        for (doc_grads, loss) in &batch_results {
            for (i, grad) in doc_grads.iter().enumerate() {
                avg_grads[i] += grad;
            }
            total_loss += loss;
        }

        let avg_loss = total_loss / (batch_size as f32);
        let grad_scale = 1.0 / (batch_size as f32);

        let lr_t = learning_rate * (1.0 - (step as f32) / (num_steps as f32));
        
        for i in 0..global_params.len() {
            let grad = avg_grads[i] * grad_scale;
            m[i] = beta1 * m[i] + (1.0 - beta1) * grad;
            v[i] = beta2 * v[i] + (1.0 - beta2) * grad.powi(2);
            let m_hat = m[i] / (1.0 - beta1.powi((step as i32) + 1));
            let v_hat = v[i] / (1.0 - beta2.powi((step as i32) + 1));
            
            global_params[i] -= lr_t * m_hat / (v_hat.sqrt() + eps_adam);
        }

        print!("step {:4} / {:4} | loss {:.4} | (calc'd on {} docs)\r", step + 1, num_steps, avg_loss, (step+1) * batch_size);
        use std::io::Write;
        std::io::stdout().flush().unwrap();
    }

    println!("\n--- inference (new, hallucinated names) ---");
    let (inference_dict, _) = build_graph(&global_params, n_layer, n_embd, block_size, vocab_size);
    let temperature = 0.5;
    for sample_idx in 0..20 {
        let mut keys = vec![Vec::new(); n_layer];
        let mut values = vec![Vec::new(); n_layer];
        let mut token_id = bos;
        let mut sample = String::new();

        for pos_id in 0..block_size {
            let logits = gpt(
                token_id, pos_id, &inference_dict, &mut keys, &mut values,
                n_layer, n_head, head_dim
            );
            
            let scaled_logits = Tensor::scale(&logits, 1.0 / temperature);
            // We just extract the forward probabilities easily!
            let vx = scaled_logits.as_vector();
            let max_val = vx.iter().fold(f32::NEG_INFINITY, |a: f32, &b| a.max(b));
            let exps = vx.mapv(|v| (v - max_val).exp());
            let sum_exps = exps.sum();
            let probs = &exps / sum_exps;
            
            let prob_data = probs.as_slice().unwrap();
            
            token_id = rng.choices(prob_data);
            if token_id == bos {
                break;
            }
            sample.push(uchars[token_id]);
        }
        println!("sample {:2}: {}", sample_idx + 1, sample);
    }
}
