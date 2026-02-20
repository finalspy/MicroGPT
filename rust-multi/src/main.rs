use rayon::prelude::*;
use std::cell::RefCell;
use std::collections::HashSet;
use std::f64;
use std::fs;
use std::rc::Rc;

// --- 1. Utilities (Random Number Generation) without external crates ---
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
    fn random(&mut self) -> f64 {
        self.next_u32() as f64 / 4294967296.0
    }
    fn gauss(&mut self, mu: f64, sigma: f64) -> f64 {
        let mut u = self.random();
        while u == 0.0 {
            u = self.random();
        }
        let v = self.random();
        let z = (-2.0 * u.ln()).sqrt() * (2.0 * f64::consts::PI * v).cos();
        mu + z * sigma
    }
    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u32() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
    fn choices(&mut self, weights: &[f64]) -> usize {
        let total: f64 = weights.iter().sum();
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

// --- 2. Autograd Engine (Non-Atomic, Single Threaded Graph) ---
// For massive multi-core scaling, each thread will instantiate its OWN independent execution graph
// using standard fast Rc<RefCell>. This avoids all lock-contention, atomics overhead, and false sharing.
#[derive(Clone)]
struct Value(Rc<RefCell<ValueInner>>);

struct ValueInner {
    data: f64,
    grad: f64,
    children: Vec<Value>,
    local_grads: Vec<f64>,
}

impl Value {
    fn new(data: f64) -> Self {
        Value(Rc::new(RefCell::new(ValueInner {
            data,
            grad: 0.0,
            children: vec![],
            local_grads: vec![],
        })))
    }

    fn new_node(data: f64, children: Vec<Value>, local_grads: Vec<f64>) -> Self {
        Value(Rc::new(RefCell::new(ValueInner {
            data,
            grad: 0.0,
            children,
            local_grads,
        })))
    }

    fn data(&self) -> f64 {
        self.0.borrow().data
    }
    fn grad(&self) -> f64 {
        self.0.borrow().grad
    }
    #[allow(dead_code)]
    fn set_data(&self, v: f64) {
        self.0.borrow_mut().data = v;
    }
    fn set_grad(&self, v: f64) {
        self.0.borrow_mut().grad = v;
    }
    fn add_grad(&self, v: f64) {
        self.0.borrow_mut().grad += v;
    }

    fn relu(&self) -> Self {
        let val = self.data();
        let out = if val > 0.0 { val } else { 0.0 };
        let local_grad = if val > 0.0 { 1.0 } else { 0.0 };
        Value::new_node(out, vec![self.clone()], vec![local_grad])
    }

    fn exp(&self) -> Self {
        let out = self.data().exp();
        Value::new_node(out, vec![self.clone()], vec![out])
    }

    fn log(&self) -> Self {
        let out = self.data().ln();
        Value::new_node(out, vec![self.clone()], vec![1.0 / self.data()])
    }

    fn powf(&self, other: f64) -> Self {
        let val = self.data();
        let out = val.powf(other);
        let grad = other * val.powf(other - 1.0);
        Value::new_node(out, vec![self.clone()], vec![grad])
    }

    fn backward(&self) {
        let mut topo = vec![];
        let mut visited = HashSet::new();

        fn build_topo(v: &Value, topo: &mut Vec<Value>, visited: &mut HashSet<*const ValueInner>) {
            let ptr = v.0.as_ptr() as *const ValueInner;
            if !visited.contains(&ptr) {
                visited.insert(ptr);
                for child in &v.0.borrow().children {
                    build_topo(child, topo, visited);
                }
                topo.push(v.clone());
            }
        }
        build_topo(self, &mut topo, &mut visited);

        self.set_grad(1.0);
        for v in topo.iter().rev() {
            let v_inner = v.0.borrow();
            let g = v_inner.grad;
            for (child, &local_grad) in v_inner.children.iter().zip(v_inner.local_grads.iter()) {
                child.add_grad(local_grad * g);
            }
        }
    }
}

// Operator overloads
impl std::ops::Add for &Value {
    type Output = Value;
    fn add(self, other: Self) -> Value {
        Value::new_node(
            self.data() + other.data(),
            vec![self.clone(), other.clone()],
            vec![1.0, 1.0],
        )
    }
}
impl std::ops::Sub for &Value {
    type Output = Value;
    fn sub(self, other: Self) -> Value {
        Value::new_node(
            self.data() - other.data(),
            vec![self.clone(), other.clone()],
            vec![1.0, -1.0],
        )
    }
}
impl std::ops::Mul for &Value {
    type Output = Value;
    fn mul(self, other: Self) -> Value {
        Value::new_node(
            self.data() * other.data(),
            vec![self.clone(), other.clone()],
            vec![other.data(), self.data()],
        )
    }
}
impl std::ops::Div for &Value {
    type Output = Value;
    fn div(self, other: Self) -> Value {
        let out = self.data() / other.data();
        let v_other = other.data();
        Value::new_node(
            out,
            vec![self.clone(), other.clone()],
            vec![1.0 / v_other, -self.data() / (v_other * v_other)],
        )
    }
}
impl std::ops::Add<f64> for &Value {
    type Output = Value;
    fn add(self, other: f64) -> Value {
        self + &Value::new(other)
    }
}
impl std::ops::Sub<f64> for &Value {
    type Output = Value;
    fn sub(self, other: f64) -> Value {
        self - &Value::new(other)
    }
}
impl std::ops::Mul<f64> for &Value {
    type Output = Value;
    fn mul(self, other: f64) -> Value {
        self * &Value::new(other)
    }
}
impl std::ops::Div<f64> for &Value {
    type Output = Value;
    fn div(self, other: f64) -> Value {
        self / &Value::new(other)
    }
}
impl std::ops::Neg for &Value {
    type Output = Value;
    fn neg(self) -> Value {
        self * -1.0
    }
}

// --- 3. Neural Network Math ---
fn linear(x: &[Value], w: &[Vec<Value>]) -> Vec<Value> {
    w.iter()
        .map(|wo| {
            let mut sum = Value::new(0.0);
            for (wi, xi) in wo.iter().zip(x.iter()) {
                sum = &sum + &(wi * xi);
            }
            sum
        })
        .collect()
}

fn softmax(logits: &[Value]) -> Vec<Value> {
    let max_val = logits
        .iter()
        .map(|v| v.data())
        .fold(f64::NEG_INFINITY, |a, b| a.max(b));
    let mut exps = Vec::with_capacity(logits.len());
    let mut total = Value::new(0.0);
    for val in logits {
        let exp = (val - max_val).exp();
        total = &total + &exp;
        exps.push(exp);
    }
    let mut out = Vec::with_capacity(exps.len());
    for e in exps {
        out.push(&e / &total);
    }
    out
}

fn rmsnorm(x: &[Value]) -> Vec<Value> {
    let n = x.len() as f64;
    let mut ms = Value::new(0.0);
    for xi in x {
        ms = &ms + &(xi * xi);
    }
    ms = &ms / n;
    let scale = (&ms + 1e-5).powf(-0.5);
    
    x.iter()
        .map(|xi| xi * &scale)
        .collect()
}

// --- 4. Core GPT Architecture ---
struct StateDict {
    wte: Vec<Vec<Value>>,
    wpe: Vec<Vec<Value>>,
    lm_head: Vec<Vec<Value>>,
    layers: Vec<LayerDict>,
}

struct LayerDict {
    attn_wq: Vec<Vec<Value>>,
    attn_wk: Vec<Vec<Value>>,
    attn_wv: Vec<Vec<Value>>,
    attn_wo: Vec<Vec<Value>>,
    mlp_fc1: Vec<Vec<Value>>,
    mlp_fc2: Vec<Vec<Value>>,
}

// Helper to rebuild graph architecture pointing to local thread-cloned values
fn build_graph(
    params: &[f64],
    n_layer: usize,
    n_embd: usize,
    block_size: usize,
    vocab_size: usize,
) -> (StateDict, Vec<Value>) {
    let param_values: Vec<Value> = params.iter().map(|&p| Value::new(p)).collect();
    let mut offset = 0;

    let mut take_matrix = |rows, cols| {
        let mut mat = Vec::with_capacity(rows);
        for _ in 0..rows {
            let mut row = Vec::with_capacity(cols);
            for _ in 0..cols {
                row.push(param_values[offset].clone());
                offset += 1;
            }
            mat.push(row);
        }
        mat
    };

    let wte = take_matrix(vocab_size, n_embd);
    let wpe = take_matrix(block_size, n_embd);
    let lm_head = take_matrix(vocab_size, n_embd);
    
    let mut layers = Vec::with_capacity(n_layer);
    for _ in 0..n_layer {
        layers.push(LayerDict {
            attn_wq: take_matrix(n_embd, n_embd),
            attn_wk: take_matrix(n_embd, n_embd),
            attn_wv: take_matrix(n_embd, n_embd),
            attn_wo: take_matrix(n_embd, n_embd),
            mlp_fc1: take_matrix(4 * n_embd, n_embd),
            mlp_fc2: take_matrix(n_embd, 4 * n_embd),
        });
    }

    (StateDict { wte, wpe, lm_head, layers }, param_values)
}

fn gpt(
    token_id: usize,
    pos_id: usize,
    state_dict: &StateDict,
    keys: &mut Vec<Vec<Vec<Value>>>,
    values: &mut Vec<Vec<Vec<Value>>>,
    _n_layer: usize,
    n_head: usize,
    head_dim: usize,
) -> Vec<Value> {
    let tok_emb = &state_dict.wte[token_id];
    let pos_emb = &state_dict.wpe[pos_id];
    let mut x = Vec::with_capacity(tok_emb.len());
    for (t, p) in tok_emb.iter().zip(pos_emb.iter()) {
        x.push(t + p);
    }
    x = rmsnorm(&x);

    for (li, layer) in state_dict.layers.iter().enumerate() {
        let x_residual = x.clone();
        x = rmsnorm(&x);
        let q = linear(&x, &layer.attn_wq);
        let k = linear(&x, &layer.attn_wk);
        let v = linear(&x, &layer.attn_wv);
        keys[li].push(k.clone());
        values[li].push(v.clone());

        let mut x_attn = Vec::with_capacity(x.len());
        for h in 0..n_head {
            let hs = h * head_dim;
            let q_h = &q[hs..hs + head_dim];
            
            let mut k_h = Vec::new();
            for ki in &keys[li] { k_h.push(&ki[hs..hs + head_dim]); }
            let mut v_h = Vec::new();
            for vi in &values[li] { v_h.push(&vi[hs..hs + head_dim]); }

            let mut attn_logits = Vec::new();
            for t in 0..k_h.len() {
                let mut sum = Value::new(0.0);
                for j in 0..head_dim {
                    sum = &sum + &(&q_h[j] * &k_h[t][j]);
                }
                attn_logits.push(&sum / (head_dim as f64).sqrt());
            }
            let attn_weights = softmax(&attn_logits);

            let mut head_out = Vec::new();
            for j in 0..head_dim {
                let mut sum = Value::new(0.0);
                for t in 0..v_h.len() {
                    sum = &sum + &(&attn_weights[t] * &v_h[t][j]);
                }
                head_out.push(sum);
            }
            x_attn.extend(head_out);
        }
        x = linear(&x_attn, &layer.attn_wo);
        x = x.iter().zip(x_residual.iter()).map(|(a, b)| a + b).collect();

        let x_residual = x.clone();
        x = rmsnorm(&x);
        x = linear(&x, &layer.mlp_fc1);
        x = x.iter().map(|xi| xi.relu()).collect();
        x = linear(&x, &layer.mlp_fc2);
        x = x.iter().zip(x_residual.iter()).map(|(a, b)| a + b).collect();
    }

    linear(&x, &state_dict.lm_head)
}

// --- 5. Main Execution ---
fn main() {
    let mut rng = Rng::new(42);

    let contents = fs::read_to_string("../input.txt").expect("Could not read ../input.txt");
    let mut docs: Vec<String> = contents
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    rng.shuffle(&mut docs);
    println!("num docs: {}", docs.len());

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
    println!("vocab size: {}", vocab_size);

    let n_layer = 1;
    let n_embd = 16;
    let block_size = 16;
    let n_head = 4;
    let head_dim = n_embd / n_head;

    // 1. Initialize Flat Weights Buffer globally
    let total_params = vocab_size * n_embd     // wte
        + block_size * n_embd                  // wpe
        + vocab_size * n_embd                  // lm_head
        + n_layer * ( // Layers
            4 * (n_embd * n_embd)              // wq, wk, wv, wo
            + 4 * n_embd * n_embd              // fc1
            + n_embd * 4 * n_embd              // fc2
        );
    
    let mut global_params: Vec<f64> = (0..total_params).map(|_| rng.gauss(0.0, 0.08)).collect();
    println!("num params: {}", global_params.len());

    let learning_rate = 0.01;
    let beta1 = 0.85;
    let beta2 = 0.99;
    let eps_adam = 1e-8;
    let mut m = vec![0.0; global_params.len()];
    let mut v = vec![0.0; global_params.len()];

    let num_steps = 1000;
    // Batch size maps optimally to available hardware logical processors to avoid oversubscription
    let batch_size = rayon::current_num_threads(); 

    for step in 0..num_steps {
        // Collect a batch of independent documents for this step
        let batch_docs: Vec<&String> = (0..batch_size)
            .map(|i| &docs[(step * batch_size + i) % docs.len()])
            .collect();

        // ----------------------------------------------------
        // PARALLEL BATCH EXECUTION (Lock-Free)
        // Each thread fully instantiates the local Value graph from global raw f64!
        // ----------------------------------------------------
        let batch_results: Vec<(Vec<f64>, f64)> = batch_docs.par_iter().map(|doc| {
            // Re-build graph values for this doc individually to avoid ALL locks across threads!
            let (state_dict, ordered_graph_values) = build_graph(&global_params, n_layer, n_embd, block_size, vocab_size);
            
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
                let probs = softmax(&logits);
                let loss_t = -&probs[target_id].log();
                doc_losses.push(loss_t);
            }

            let mut loss = Value::new(0.0);
            for l in &doc_losses {
                loss = &loss + l;
            }
            loss = &loss / (n as f64);
            loss.backward();

            // Extract precisely computed independent gradients back into a raw flat f64 Vec
            let doc_grads: Vec<f64> = ordered_graph_values.iter().map(|v| v.grad()).collect();
            (doc_grads, loss.data())
        }).collect();

        // Single threaded fast-reduction of batch gradients 
        let mut avg_grads = vec![0.0; global_params.len()];
        let mut total_loss = 0.0;

        for (doc_grads, loss) in &batch_results {
            for (i, grad) in doc_grads.iter().enumerate() {
                avg_grads[i] += grad;
            }
            total_loss += loss;
        }

        let avg_loss = total_loss / (batch_size as f64);
        let grad_scale = 1.0 / (batch_size as f64);

        let lr_t = learning_rate * (1.0 - (step as f64) / (num_steps as f64));
        
        // Adam optimization sequentially on the global weights from the scaled reduced gradients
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

    let temperature = 0.5;
    println!("\n--- inference (new, hallucinated names) ---");
    let (inference_dict, _) = build_graph(&global_params, n_layer, n_embd, block_size, vocab_size);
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
            
            let scaled_logits: Vec<Value> = logits.iter().map(|l| l / temperature).collect();
            let probs = softmax(&scaled_logits);
            let prob_data: Vec<f64> = probs.iter().map(|p| p.data()).collect();
            
            token_id = rng.choices(&prob_data);
            if token_id == bos {
                break;
            }
            sample.push(uchars[token_id]);
        }
        println!("sample {:2}: {}", sample_idx + 1, sample);
    }
}
