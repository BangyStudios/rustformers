mod tensor;
mod transformer;

use crate::tensor::cross_entropy_loss;
use transformer::TransformerModel;

fn toy_dataset() -> Vec<(Vec<usize>, usize)> {
    let patterns = vec![
        vec![0, 0, 0, 0],
        vec![0, 0, 0, 1],
        vec![0, 0, 1, 0],
        vec![0, 0, 1, 1],
        vec![0, 1, 0, 0],
        vec![0, 1, 0, 1],
        vec![0, 1, 1, 0],
        vec![1, 0, 0, 1],
        vec![1, 0, 1, 0],
        vec![1, 1, 0, 0],
        vec![1, 1, 0, 1],
        vec![1, 1, 1, 0],
        vec![1, 1, 1, 1],
    ];
    patterns
        .into_iter()
        .map(|seq| {
            let sum: usize = seq.iter().copied().sum();
            let label = if sum >= 2 { 1 } else { 0 };
            (seq, label)
        })
        .collect()
}

fn train_model(
    model: &mut TransformerModel,
    dataset: &[(Vec<usize>, usize)],
    epochs: usize,
    lr: f32,
) {
    for epoch in 0..epochs {
        let mut total_loss = 0.0;
        for (tokens, label) in dataset.iter() {
            model.zero_grad();
            let logits = model.logits(tokens);
            let (loss, grad_logits) = cross_entropy_loss(&logits, *label);
            total_loss += loss;
            model.backward_from_logits(&grad_logits);
            model.step(lr);
        }
        println!(
            "[Epoch {:2}] avg loss {:.4}",
            epoch + 1,
            total_loss / dataset.len() as f32
        );
    }
}

fn inference(model: &mut TransformerModel, tokens: &[usize]) {
    let logits = model.logits(tokens);
    let probs = logits.softmax_rows();
    let mut best = 0;
    let mut best_score = f32::NEG_INFINITY;
    for (idx, &value) in probs.data.iter().enumerate() {
        if value > best_score {
            best_score = value;
            best = idx;
        }
    }
    println!(
        "Input {:?} -> class {} (confidence {:.2})",
        tokens, best, best_score
    );
}

fn main() {
    let dataset = toy_dataset();
    let vocab_size = 2;
    let seq_len = 4;
    let mut model = TransformerModel::new(
        vocab_size, // binary tokens
        16,         // d_model
        2,          // multi-heads
        32,         // feed-forward hidden size
        2,          // encoder layers
        1,          // decoder layers (unused but included)
        seq_len,    // maximum sequence length
        2,          // two classes
    );

    println!("Training transformer classifier on a toy parity task");
    train_model(&mut model, &dataset, 20, 0.05);

    println!("\nInference on training samples:");
    for (tokens, label) in dataset.iter() {
        inference(&mut model, tokens);
        println!("  expected label {}", label);
    }

    let extra = vec![1, 0, 1, 0];
    println!("\nExtra inference example:");
    inference(&mut model, &extra);

    let sample = &dataset[0].0;
    let embedded = model.embedding.forward(sample);
    let memory = model.encoder.forward(&embedded);
    let decoder_output = model.decoder.forward(&embedded, &memory);
    println!(
        "\nDecoder demo produced a tensor of shape {}x{}",
        decoder_output.rows, decoder_output.cols
    );
}
