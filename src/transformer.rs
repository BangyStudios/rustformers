use crate::tensor::Tensor;

const EPSILON: f32 = 1e-5;
const MASK_BLOCK: f32 = -1e9;

fn elementwise_mul(a: &Tensor, b: &Tensor) -> Tensor {
    assert_eq!(a.rows, b.rows);
    assert_eq!(a.cols, b.cols);
    let mut out = Tensor::zeros(a.rows, a.cols);
    for i in 0..a.data.len() {
        out.data[i] = a.data[i] * b.data[i];
    }
    out
}

fn split_heads(tensor: &Tensor, num_heads: usize) -> Vec<Tensor> {
    assert_eq!(
        tensor.cols % num_heads,
        0,
        "Tensor columns {} not divisible by heads {}",
        tensor.cols,
        num_heads
    );
    let head_dim = tensor.cols / num_heads;
    let mut heads = Vec::with_capacity(num_heads);
    for head in 0..num_heads {
        let mut data = Vec::with_capacity(tensor.rows * head_dim);
        for row in 0..tensor.rows {
            let row_start = row * tensor.cols + head * head_dim;
            data.extend_from_slice(&tensor.data[row_start..row_start + head_dim]);
        }
        heads.push(Tensor::from_vec(tensor.rows, head_dim, data));
    }
    heads
}

fn combine_heads(heads: &[Tensor]) -> Tensor {
    if heads.is_empty() {
        return Tensor::zeros(0, 0);
    }
    let rows = heads[0].rows;
    let head_dim = heads[0].cols;
    let mut total = Tensor::zeros(rows, head_dim * heads.len());
    for (index, head) in heads.iter().enumerate() {
        add_head_into(&mut total, head, index, head_dim);
    }
    total
}

fn add_head_into(dest: &mut Tensor, head: &Tensor, index: usize, head_dim: usize) {
    assert_eq!(head.rows, dest.rows);
    let offset = index * head_dim;
    for row in 0..dest.rows {
        for col in 0..head_dim {
            let dest_idx = row * dest.cols + offset + col;
            let head_idx = row * head.cols + col;
            dest.data[dest_idx] += head.data[head_idx];
        }
    }
}

fn lower_triangle_mask(size: usize) -> Tensor {
    let mut data = vec![0.0; size * size];
    for row in 0..size {
        for col in (row + 1)..size {
            data[row * size + col] = MASK_BLOCK;
        }
    }
    Tensor::from_vec(size, size, data)
}

trait Trainable {
    fn zero_grad(&mut self);
    fn step(&mut self, lr: f32);
}

pub struct Embedding {
    pub weight: Tensor,
    pub grad: Tensor,
    cache_indices: Vec<usize>,
}

impl Embedding {
    pub fn new(vocab: usize, dims: usize) -> Self {
        Self {
            weight: Tensor::random(vocab, dims, -0.1, 0.1),
            grad: Tensor::zeros(vocab, dims),
            cache_indices: Vec::new(),
        }
    }

    pub fn forward(&mut self, tokens: &[usize]) -> Tensor {
        self.cache_indices = tokens.to_vec();
        let dims = self.weight.cols;
        let mut data = Vec::with_capacity(tokens.len() * dims);
        for &token in tokens {
            let start = token * dims;
            data.extend_from_slice(&self.weight.data[start..start + dims]);
        }
        Tensor::from_vec(tokens.len(), dims, data)
    }

    pub fn backward(&mut self, grad: &Tensor) {
        assert_eq!(grad.rows, self.cache_indices.len());
        for (row, &token) in self.cache_indices.iter().enumerate() {
            for col in 0..grad.cols {
                let src = row * grad.cols + col;
                let dst = token * self.weight.cols + col;
                self.grad.data[dst] += grad.data[src];
            }
        }
    }
}

impl Trainable for Embedding {
    fn zero_grad(&mut self) {
        for val in self.grad.data.iter_mut() {
            *val = 0.0;
        }
    }

    fn step(&mut self, lr: f32) {
        for i in 0..self.weight.data.len() {
            self.weight.data[i] -= lr * self.grad.data[i];
        }
    }
}

pub struct LinearLayer {
    pub weight: Tensor,
    pub bias: Vec<f32>,
    pub grad_weight: Tensor,
    pub grad_bias: Vec<f32>,
    cache_input: Tensor,
}

impl LinearLayer {
    pub fn new(in_features: usize, out_features: usize) -> Self {
        Self {
            weight: Tensor::random(in_features, out_features, -0.1, 0.1),
            bias: vec![0.0; out_features],
            grad_weight: Tensor::zeros(in_features, out_features),
            grad_bias: vec![0.0; out_features],
            cache_input: Tensor::zeros(0, 0),
        }
    }

    pub fn forward(&mut self, input: &Tensor) -> Tensor {
        self.cache_input = input.clone();
        let mut out = input.matmul(&self.weight);
        out.add_bias(&self.bias);
        out
    }

    pub fn backward(&mut self, grad_output: &Tensor) -> Tensor {
        let input_t = self.cache_input.transpose();
        let grad_w = input_t.matmul(grad_output);
        self.grad_weight.add_assign(&grad_w);

        for col in 0..grad_output.cols {
            let mut sum = 0.0;
            for row in 0..grad_output.rows {
                sum += grad_output.data[row * grad_output.cols + col];
            }
            self.grad_bias[col] += sum;
        }

        let weight_t = self.weight.transpose();
        grad_output.matmul(&weight_t)
    }
}

impl Trainable for LinearLayer {
    fn zero_grad(&mut self) {
        self.grad_weight = Tensor::zeros(self.grad_weight.rows, self.grad_weight.cols);
        for val in self.grad_bias.iter_mut() {
            *val = 0.0;
        }
    }

    fn step(&mut self, lr: f32) {
        for i in 0..self.weight.data.len() {
            self.weight.data[i] -= lr * self.grad_weight.data[i];
        }
        for i in 0..self.bias.len() {
            self.bias[i] -= lr * self.grad_bias[i];
        }
    }
}

pub struct FeedForward {
    pub fc1: LinearLayer,
    pub fc2: LinearLayer,
    cache_pre_activation: Tensor,
}

impl FeedForward {
    pub fn new(d_model: usize, hidden: usize) -> Self {
        Self {
            fc1: LinearLayer::new(d_model, hidden),
            fc2: LinearLayer::new(hidden, d_model),
            cache_pre_activation: Tensor::zeros(0, 0),
        }
    }

    pub fn forward(&mut self, input: &Tensor) -> Tensor {
        let hidden = self.fc1.forward(input);
        self.cache_pre_activation = hidden.clone();
        let activated = hidden.relu();
        self.fc2.forward(&activated)
    }

    pub fn backward(&mut self, grad_output: &Tensor) -> Tensor {
        let grad_hidden = self.fc2.backward(grad_output);
        let relu_mask = self.cache_pre_activation.relu_grad();
        let grad_after_relu = elementwise_mul(&grad_hidden, &relu_mask);
        self.fc1.backward(&grad_after_relu)
    }
}

impl Trainable for FeedForward {
    fn zero_grad(&mut self) {
        self.fc1.zero_grad();
        self.fc2.zero_grad();
    }

    fn step(&mut self, lr: f32) {
        self.fc1.step(lr);
        self.fc2.step(lr);
    }
}

pub struct LayerNorm {
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
    pub grad_gamma: Vec<f32>,
    pub grad_beta: Vec<f32>,
    cache_norm: Tensor,
    cache_mean: Vec<f32>,
    cache_inv_std: Vec<f32>,
}

impl LayerNorm {
    pub fn new(d_model: usize) -> Self {
        Self {
            gamma: vec![1.0; d_model],
            beta: vec![0.0; d_model],
            grad_gamma: vec![0.0; d_model],
            grad_beta: vec![0.0; d_model],
            cache_norm: Tensor::zeros(0, 0),
            cache_mean: Vec::new(),
            cache_inv_std: Vec::new(),
        }
    }

    pub fn forward(&mut self, input: &Tensor) -> Tensor {
        self.cache_norm = Tensor::zeros(input.rows, input.cols);
        self.cache_mean = vec![0.0; input.rows];
        self.cache_inv_std = vec![0.0; input.rows];
        let mut output = Tensor::zeros(input.rows, input.cols);
        for row in 0..input.rows {
            let row_start = row * input.cols;
            let mut mean = 0.0;
            for col in 0..input.cols {
                mean += input.data[row_start + col];
            }
            mean /= input.cols as f32;
            let mut var = 0.0;
            for col in 0..input.cols {
                let diff = input.data[row_start + col] - mean;
                var += diff * diff;
            }
            var /= input.cols as f32;
            let inv_std = 1.0 / (var + EPSILON).sqrt();
            self.cache_mean[row] = mean;
            self.cache_inv_std[row] = inv_std;
            for col in 0..input.cols {
                let idx = row_start + col;
                let normalized = (input.data[idx] - mean) * inv_std;
                self.cache_norm.data[idx] = normalized;
                output.data[idx] = normalized * self.gamma[col] + self.beta[col];
            }
        }
        output
    }

    pub fn backward(&mut self, grad_output: &Tensor) -> Tensor {
        assert_eq!(grad_output.rows, self.cache_norm.rows);
        assert_eq!(grad_output.cols, self.cache_norm.cols);
        let mut grad_input = Tensor::zeros(grad_output.rows, grad_output.cols);
        let features = grad_output.cols as f32;
        for row in 0..grad_output.rows {
            let row_start = row * grad_output.cols;
            let mut sum_dy_hat = 0.0;
            let mut sum_dy_hat_xhat = 0.0;
            for col in 0..grad_output.cols {
                let idx = row_start + col;
                let dy_hat = grad_output.data[idx] * self.gamma[col];
                let x_hat = self.cache_norm.data[idx];
                sum_dy_hat += dy_hat;
                sum_dy_hat_xhat += dy_hat * x_hat;
                self.grad_gamma[col] += grad_output.data[idx] * x_hat;
                self.grad_beta[col] += grad_output.data[idx];
            }
            for col in 0..grad_output.cols {
                let idx = row_start + col;
                let dy_hat = grad_output.data[idx] * self.gamma[col];
                let x_hat = self.cache_norm.data[idx];
                grad_input.data[idx] = self.cache_inv_std[row] / features
                    * (features * dy_hat - sum_dy_hat - x_hat * sum_dy_hat_xhat);
            }
        }
        grad_input
    }
}

impl Trainable for LayerNorm {
    fn zero_grad(&mut self) {
        for val in self.grad_gamma.iter_mut() {
            *val = 0.0;
        }
        for val in self.grad_beta.iter_mut() {
            *val = 0.0;
        }
    }

    fn step(&mut self, lr: f32) {
        for i in 0..self.gamma.len() {
            self.gamma[i] -= lr * self.grad_gamma[i];
            self.beta[i] -= lr * self.grad_beta[i];
        }
    }
}

pub struct AttentionBackward {
    pub grad_query: Tensor,
    pub grad_context: Tensor,
}

pub struct MultiHeadAttention {
    pub num_heads: usize,
    pub head_dim: usize,
    pub scale: f32,
    pub w_q: LinearLayer,
    pub w_k: LinearLayer,
    pub w_v: LinearLayer,
    pub out_proj: LinearLayer,
    cache_q_heads: Vec<Tensor>,
    cache_k_heads: Vec<Tensor>,
    cache_v_heads: Vec<Tensor>,
    cache_attn: Vec<Tensor>,
    cache_query_rows: usize,
    cache_context_rows: usize,
    cache_context_is_input: bool,
}

impl MultiHeadAttention {
    pub fn new(d_model: usize, num_heads: usize) -> Self {
        let head_dim = d_model / num_heads;
        Self {
            num_heads,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
            w_q: LinearLayer::new(d_model, d_model),
            w_k: LinearLayer::new(d_model, d_model),
            w_v: LinearLayer::new(d_model, d_model),
            out_proj: LinearLayer::new(d_model, d_model),
            cache_q_heads: Vec::new(),
            cache_k_heads: Vec::new(),
            cache_v_heads: Vec::new(),
            cache_attn: Vec::new(),
            cache_query_rows: 0,
            cache_context_rows: 0,
            cache_context_is_input: true,
        }
    }

    pub fn forward(
        &mut self,
        input: &Tensor,
        context: Option<&Tensor>,
        mask: Option<&Tensor>,
    ) -> Tensor {
        let kv = context.unwrap_or(input);
        self.cache_query_rows = input.rows;
        self.cache_context_rows = kv.rows;
        self.cache_context_is_input = context.is_none();

        let q = self.w_q.forward(input);
        let k = self.w_k.forward(kv);
        let v = self.w_v.forward(kv);

        self.cache_q_heads = split_heads(&q, self.num_heads);
        self.cache_k_heads = split_heads(&k, self.num_heads);
        self.cache_v_heads = split_heads(&v, self.num_heads);

        let mut head_outputs = Vec::with_capacity(self.num_heads);
        self.cache_attn.clear();
        for head in 0..self.num_heads {
            let mut scores = self.cache_q_heads[head].matmul(&self.cache_k_heads[head].transpose());
            for val in scores.data.iter_mut() {
                *val *= self.scale;
            }
            if let Some(mask) = mask {
                scores.add_assign(mask);
            }
            let probs = scores.softmax_rows();
            let head_output = probs.matmul(&self.cache_v_heads[head]);
            head_outputs.push(head_output);
            self.cache_attn.push(probs);
        }

        let combined = combine_heads(&head_outputs);
        self.out_proj.forward(&combined)
    }

    pub fn backward(&mut self, grad_output: &Tensor) -> AttentionBackward {
        let grad_combined = self.out_proj.backward(grad_output);
        let grad_heads = split_heads(&grad_combined, self.num_heads);

        let mut grad_q = Tensor::zeros(self.cache_query_rows, self.num_heads * self.head_dim);
        let mut grad_k = Tensor::zeros(self.cache_context_rows, self.num_heads * self.head_dim);
        let mut grad_v = Tensor::zeros(self.cache_context_rows, self.num_heads * self.head_dim);

        for head in 0..self.num_heads {
            let attn_probs = &self.cache_attn[head];
            let q = &self.cache_q_heads[head];
            let k = &self.cache_k_heads[head];
            let v = &self.cache_v_heads[head];
            let grad_head = &grad_heads[head];

            let grad_attn = grad_head.matmul(&v.transpose());
            let grad_scores = Tensor::softmax_backward(attn_probs, &grad_attn);
            let scaled = grad_scores.scale(self.scale);

            let grad_q_head = scaled.matmul(k);
            let grad_k_head = scaled.transpose().matmul(q);
            let grad_v_head = attn_probs.transpose().matmul(grad_head);

            add_head_into(&mut grad_q, &grad_q_head, head, self.head_dim);
            add_head_into(&mut grad_k, &grad_k_head, head, self.head_dim);
            add_head_into(&mut grad_v, &grad_v_head, head, self.head_dim);
        }

        let grad_query = self.w_q.backward(&grad_q);
        let grad_k_total = self.w_k.backward(&grad_k);
        let grad_v_total = self.w_v.backward(&grad_v);
        let grad_context = grad_k_total.add(&grad_v_total);
        AttentionBackward {
            grad_query,
            grad_context,
        }
    }
}

impl Trainable for MultiHeadAttention {
    fn zero_grad(&mut self) {
        self.w_q.zero_grad();
        self.w_k.zero_grad();
        self.w_v.zero_grad();
        self.out_proj.zero_grad();
    }

    fn step(&mut self, lr: f32) {
        self.w_q.step(lr);
        self.w_k.step(lr);
        self.w_v.step(lr);
        self.out_proj.step(lr);
    }
}

pub struct TransformerEncoderLayer {
    pub attention: MultiHeadAttention,
    pub norm1: LayerNorm,
    pub feed_forward: FeedForward,
    pub norm2: LayerNorm,
}

impl TransformerEncoderLayer {
    pub fn new(d_model: usize, num_heads: usize, hidden: usize) -> Self {
        Self {
            attention: MultiHeadAttention::new(d_model, num_heads),
            norm1: LayerNorm::new(d_model),
            feed_forward: FeedForward::new(d_model, hidden),
            norm2: LayerNorm::new(d_model),
        }
    }

    pub fn forward(&mut self, input: &Tensor) -> Tensor {
        let attn_out = self.attention.forward(input, None, None);
        let add1 = input.add(&attn_out);
        let norm1_out = self.norm1.forward(&add1);
        let ff_out = self.feed_forward.forward(&norm1_out);
        let add2 = norm1_out.add(&ff_out);
        self.norm2.forward(&add2)
    }

    pub fn backward(&mut self, grad_output: &Tensor) -> Tensor {
        let grad_add2 = self.norm2.backward(grad_output);
        let grad_ff = self.feed_forward.backward(&grad_add2);
        let mut grad_norm1 = grad_add2.clone();
        grad_norm1.add_assign(&grad_ff);
        let grad_add1 = self.norm1.backward(&grad_norm1);
        let attn_grad = self.attention.backward(&grad_add1);
        let mut grad_input = grad_add1.clone();
        grad_input.add_assign(&attn_grad.grad_query);
        if self.attention.cache_context_is_input {
            grad_input.add_assign(&attn_grad.grad_context);
        }
        grad_input
    }
}

impl Trainable for TransformerEncoderLayer {
    fn zero_grad(&mut self) {
        self.attention.zero_grad();
        self.norm1.zero_grad();
        self.feed_forward.zero_grad();
        self.norm2.zero_grad();
    }

    fn step(&mut self, lr: f32) {
        self.attention.step(lr);
        self.norm1.step(lr);
        self.feed_forward.step(lr);
        self.norm2.step(lr);
    }
}

pub struct TransformerEncoder {
    pub layers: Vec<TransformerEncoderLayer>,
}

impl TransformerEncoder {
    pub fn new(num_layers: usize, d_model: usize, num_heads: usize, hidden: usize) -> Self {
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            layers.push(TransformerEncoderLayer::new(d_model, num_heads, hidden));
        }
        Self { layers }
    }

    pub fn forward(&mut self, input: &Tensor) -> Tensor {
        let mut current = input.clone();
        for layer in self.layers.iter_mut() {
            current = layer.forward(&current);
        }
        current
    }

    pub fn backward(&mut self, grad_output: &Tensor) -> Tensor {
        let mut grad = grad_output.clone();
        for layer in self.layers.iter_mut().rev() {
            grad = layer.backward(&grad);
        }
        grad
    }

    pub fn zero_grad(&mut self) {
        for layer in self.layers.iter_mut() {
            layer.zero_grad();
        }
    }

    pub fn step(&mut self, lr: f32) {
        for layer in self.layers.iter_mut() {
            layer.step(lr);
        }
    }
}

pub struct TransformerDecoderLayer {
    pub self_attention: MultiHeadAttention,
    pub cross_attention: MultiHeadAttention,
    pub norm1: LayerNorm,
    pub norm2: LayerNorm,
    pub feed_forward: FeedForward,
    pub norm3: LayerNorm,
}

impl TransformerDecoderLayer {
    pub fn new(d_model: usize, num_heads: usize, hidden: usize) -> Self {
        Self {
            self_attention: MultiHeadAttention::new(d_model, num_heads),
            cross_attention: MultiHeadAttention::new(d_model, num_heads),
            norm1: LayerNorm::new(d_model),
            norm2: LayerNorm::new(d_model),
            feed_forward: FeedForward::new(d_model, hidden),
            norm3: LayerNorm::new(d_model),
        }
    }

    pub fn forward(&mut self, input: &Tensor, memory: &Tensor, mask: Option<&Tensor>) -> Tensor {
        let self_attn = self.self_attention.forward(input, None, mask);
        let add1 = input.add(&self_attn);
        let norm1_out = self.norm1.forward(&add1);
        let cross_attn = self.cross_attention.forward(&norm1_out, Some(memory), None);
        let add2 = norm1_out.add(&cross_attn);
        let norm2_out = self.norm2.forward(&add2);
        let ff = self.feed_forward.forward(&norm2_out);
        let add3 = norm2_out.add(&ff);
        self.norm3.forward(&add3)
    }

    #[allow(dead_code)]
    pub fn backward(&mut self, grad_output: &Tensor) -> (Tensor, Tensor) {
        let grad_add3 = self.norm3.backward(grad_output);
        let grad_ff = self.feed_forward.backward(&grad_add3);
        let mut grad_norm2 = grad_add3.clone();
        grad_norm2.add_assign(&grad_ff);

        let grad_norm2_act = self.norm2.backward(&grad_norm2);
        let cross_grad = self.cross_attention.backward(&grad_norm2_act);
        let mut grad_norm1 = grad_norm2_act.clone();
        grad_norm1.add_assign(&cross_grad.grad_query);

        let self_grad = self.self_attention.backward(&grad_norm1);
        let mut grad_input = grad_norm1.clone();
        grad_input.add_assign(&self_grad.grad_query);

        (
            grad_input,
            cross_grad.grad_context, // propagate to encoder
        )
    }
}

impl Trainable for TransformerDecoderLayer {
    fn zero_grad(&mut self) {
        self.self_attention.zero_grad();
        self.cross_attention.zero_grad();
        self.norm1.zero_grad();
        self.norm2.zero_grad();
        self.feed_forward.zero_grad();
        self.norm3.zero_grad();
    }

    fn step(&mut self, lr: f32) {
        self.self_attention.step(lr);
        self.cross_attention.step(lr);
        self.norm1.step(lr);
        self.norm2.step(lr);
        self.feed_forward.step(lr);
        self.norm3.step(lr);
    }
}

pub struct TransformerDecoder {
    pub layers: Vec<TransformerDecoderLayer>,
    pub mask: Tensor,
}

impl TransformerDecoder {
    pub fn new(
        num_layers: usize,
        d_model: usize,
        num_heads: usize,
        hidden: usize,
        seq_len: usize,
    ) -> Self {
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            layers.push(TransformerDecoderLayer::new(d_model, num_heads, hidden));
        }
        Self {
            layers,
            mask: lower_triangle_mask(seq_len),
        }
    }

    pub fn forward(&mut self, input: &Tensor, memory: &Tensor) -> Tensor {
        let mut current = input.clone();
        for layer in self.layers.iter_mut() {
            current = layer.forward(&current, memory, Some(&self.mask));
        }
        current
    }

    pub fn zero_grad(&mut self) {
        for layer in self.layers.iter_mut() {
            layer.zero_grad();
        }
    }

    pub fn step(&mut self, lr: f32) {
        for layer in self.layers.iter_mut() {
            layer.step(lr);
        }
    }
}

pub struct TransformerModel {
    pub embedding: Embedding,
    pub encoder: TransformerEncoder,
    pub decoder: TransformerDecoder,
    pub classifier: LinearLayer,
    pub last_seq_len: usize,
}

impl TransformerModel {
    pub fn new(
        vocab: usize,
        d_model: usize,
        num_heads: usize,
        ff_hidden: usize,
        num_encoder_layers: usize,
        num_decoder_layers: usize,
        seq_len: usize,
        num_classes: usize,
    ) -> Self {
        Self {
            embedding: Embedding::new(vocab, d_model),
            encoder: TransformerEncoder::new(num_encoder_layers, d_model, num_heads, ff_hidden),
            decoder: TransformerDecoder::new(
                num_decoder_layers,
                d_model,
                num_heads,
                ff_hidden,
                seq_len,
            ),
            classifier: LinearLayer::new(d_model, num_classes),
            last_seq_len: 0,
        }
    }

    pub fn forward_encoder(&mut self, tokens: &[usize]) -> Tensor {
        self.last_seq_len = tokens.len();
        let embedded = self.embedding.forward(tokens);
        let encoded = self.encoder.forward(&embedded);
        encoded
    }

    pub fn logits(&mut self, tokens: &[usize]) -> Tensor {
        let encoded = self.forward_encoder(tokens);
        let pooled = encoded.mean_cols();
        let pooled_tensor = Tensor::from_vec(1, pooled.len(), pooled);
        self.classifier.forward(&pooled_tensor)
    }

    pub fn backward_from_logits(&mut self, grad_logits: &Tensor) {
        let grad_pooled = self.classifier.backward(grad_logits);
        let scale = 1.0 / (self.last_seq_len as f32).max(1.0);
        let mut grad_decoder = Tensor::zeros(self.last_seq_len, grad_pooled.cols);
        for row in 0..self.last_seq_len {
            for col in 0..grad_pooled.cols {
                grad_decoder.data[row * grad_pooled.cols + col] = grad_pooled.data[col] * scale;
            }
        }
        let grad_embeddings = self.encoder.backward(&grad_decoder);
        self.embedding.backward(&grad_embeddings);
    }

    pub fn zero_grad(&mut self) {
        self.embedding.zero_grad();
        self.encoder.zero_grad();
        self.decoder.zero_grad();
        self.classifier.zero_grad();
    }

    pub fn step(&mut self, lr: f32) {
        self.embedding.step(lr);
        self.encoder.step(lr);
        self.decoder.step(lr);
        self.classifier.step(lr);
    }
}
