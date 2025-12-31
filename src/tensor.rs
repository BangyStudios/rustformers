use rand::prelude::*;

#[derive(Debug, Clone)]
pub struct Tensor {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    pub fn random(rows: usize, cols: usize, min: f32, max: f32) -> Self {
        let mut rng = rand::thread_rng();
        let mut data = Vec::with_capacity(rows * cols);
        for _ in 0..rows * cols {
            data.push(rng.gen_range(min..max));
        }
        Self { rows, cols, data }
    }

    pub fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        assert!(
            data.len() == rows * cols,
            "Data length ({}) does not match dims {}x{}",
            data.len(),
            rows,
            cols
        );
        Self { rows, cols, data }
    }

    pub fn matmul(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.cols, other.rows, "Matmul shape mismatch");
        let mut out = Tensor::zeros(self.rows, other.cols);
        for i in 0..self.rows {
            for k in 0..self.cols {
                let a = self.data[i * self.cols + k];
                for j in 0..other.cols {
                    out.data[i * other.cols + j] += a * other.data[k * other.cols + j];
                }
            }
        }
        out
    }

    pub fn transpose(&self) -> Tensor {
        let mut out = Tensor::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                out.data[j * self.rows + i] = self.data[i * self.cols + j];
            }
        }
        out
    }

    pub fn add(&self, other: &Tensor) -> Tensor {
        assert_eq!(
            self.rows, other.rows,
            "Add rows mismatch {} vs {}",
            self.rows, other.rows
        );
        assert_eq!(
            self.cols, other.cols,
            "Add cols mismatch {} vs {}",
            self.cols, other.cols
        );
        let mut out = self.clone();
        for i in 0..self.data.len() {
            out.data[i] += other.data[i];
        }
        out
    }

    pub fn add_assign(&mut self, other: &Tensor) {
        assert_eq!(self.rows, other.rows);
        assert_eq!(self.cols, other.cols);
        for i in 0..self.data.len() {
            self.data[i] += other.data[i];
        }
    }

    pub fn add_bias(&mut self, bias: &[f32]) {
        assert_eq!(
            self.cols,
            bias.len(),
            "Bias len {} does not match cols {}",
            bias.len(),
            self.cols
        );
        for row in 0..self.rows {
            for col in 0..self.cols {
                self.data[row * self.cols + col] += bias[col];
            }
        }
    }

    pub fn scale(&self, factor: f32) -> Tensor {
        let mut out = self.clone();
        for val in out.data.iter_mut() {
            *val *= factor;
        }
        out
    }

    pub fn mean_cols(&self) -> Vec<f32> {
        let mut result = vec![0.0; self.cols];
        for row in 0..self.rows {
            for col in 0..self.cols {
                result[col] += self.data[row * self.cols + col];
            }
        }
        if self.rows > 0 {
            for value in result.iter_mut() {
                *value /= self.rows as f32;
            }
        }
        result
    }

    pub fn softmax_rows(&self) -> Tensor {
        let mut out = self.clone();
        for row in 0..self.rows {
            let row_start = row * self.cols;
            let row_slice = &mut out.data[row_start..row_start + self.cols];
            let max_val = row_slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for val in row_slice.iter_mut() {
                *val = (*val - max_val).exp();
                sum += *val;
            }
            if sum != 0.0 {
                for val in row_slice.iter_mut() {
                    *val /= sum;
                }
            }
        }
        out
    }

    pub fn relu(&self) -> Tensor {
        let mut out = self.clone();
        for val in out.data.iter_mut() {
            if *val < 0.0 {
                *val = 0.0;
            }
        }
        out
    }

    pub fn relu_grad(&self) -> Tensor {
        let mut out = Tensor::zeros(self.rows, self.cols);
        for i in 0..self.data.len() {
            out.data[i] = if self.data[i] > 0.0 { 1.0 } else { 0.0 };
        }
        out
    }

    pub fn softmax_backward(probs: &Tensor, grad: &Tensor) -> Tensor {
        assert_eq!(probs.rows, grad.rows);
        assert_eq!(probs.cols, grad.cols);
        let mut out = Tensor::zeros(probs.rows, probs.cols);
        for row in 0..probs.rows {
            let row_start = row * probs.cols;
            let mut dot = 0.0;
            for col in 0..probs.cols {
                dot += grad.data[row_start + col] * probs.data[row_start + col];
            }
            for col in 0..probs.cols {
                let idx = row_start + col;
                out.data[idx] = probs.data[idx] * (grad.data[idx] - dot);
            }
        }
        out
    }
}

pub fn cross_entropy_loss(logits: &Tensor, target: usize) -> (f32, Tensor) {
    assert_eq!(logits.rows, 1, "Expected logits to have one row");
    assert!(
        target < logits.cols,
        "Target index {} out of range {}",
        target,
        logits.cols
    );
    let probs = logits.softmax_rows();
    let probability = probs.data[target].max(1e-7);
    let loss = -probability.ln();
    let mut grad = probs.clone();
    grad.data[target] -= 1.0;
    (loss, grad)
}
