//! Qwen4: gated delta-rule linear attention and Qwen Sparse Attention under
//! hyper-connections, with an n-gram engram input and a mixture-of-experts
//! feed-forward. The GGUF architecture name is `qwen4exp`.
//!
//! Port status (see docs/qwen4-port.md):
//! - [x] hyper-connection stream mixing and scatter, exact math with tests
//! - [x] QSA block selection (top-k pooled blocks, tail always visible)
//! - [ ] layer stack: 3 Gated DeltaNet + 1 QSA per stage, shared with qwen35
//! - [ ] engram input (`per_layer_token_embd`, n-gram hashing, per-layer conv)
//! - [ ] QSA indexer cache and mask in the attention block
//! - [ ] 4-bit KV storage
//!
//! Nothing here is registered in [`super::FAMILIES`] yet: the file loads its
//! parameters and the pieces below are wired in as they land.

#![allow(dead_code)] // until the layer stack uses these

use crate::loader::Loader;
use crate::LoadError;

/// The family this file will declare once the layer stack is ported.
pub(crate) const NAMES: &[&str] = &["qwen4exp", "qwen4"];

/// Everything Qwen4 reads from the GGUF header beyond the common keys.
/// Field names follow the llama.cpp hparams, the GGUF keys are quoted.
pub(crate) struct Hparams {
    /// `block_count` including the prediction block.
    pub n_layer: usize,
    /// `hyper_connection.count`: parallel residual streams per layer.
    pub hc: usize,
    /// `hyper_connection.low_rank`: bottleneck of the stream mixer.
    pub hc_low_rank: usize,
    /// `attention.head_count` of the QSA layers.
    pub n_head: usize,
    /// `attention.head_count_kv`.
    pub n_head_kv: usize,
    /// `attention.key_length`.
    pub head_dim: usize,
    /// `attention.compress_ratios`: tokens per QSA pool, 0 on GDN layers.
    pub compress_ratio: usize,
    /// `attention.indexer.head_count`.
    pub indexer_n_head: usize,
    /// `attention.indexer.key_length`.
    pub indexer_head_dim: usize,
    /// `attention.indexer.top_k`: token budget the indexer may attend to.
    pub indexer_top_k: usize,
    /// `ple.ngram_size`, `ple.heads_per_ngram`, `ple.conv_kernel`,
    /// `embedding_length_per_layer` for the engram input.
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ple_conv_kernel: usize,
    pub embd_per_layer: usize,
}

impl Hparams {
    pub(crate) fn read(l: &Loader) -> Result<Self, LoadError> {
        let n_layer = l.usize("block_count")?;
        let hc = l.usize("hyper_connection.count")?;
        let compress_ratio = l
            .usizes("attention.compress_ratios", n_layer)?
            .into_iter()
            .find(|r| *r != 0)
            .ok_or_else(|| LoadError("Qwen4 without a QSA layer".into()))?;
        Ok(Hparams {
            n_layer,
            hc,
            hc_low_rank: l.usize("hyper_connection.low_rank")?,
            n_head: l.usize("attention.head_count")?,
            n_head_kv: l.usize("attention.head_count_kv")?,
            head_dim: l.usize("attention.key_length")?,
            compress_ratio,
            indexer_n_head: l.usize("attention.indexer.head_count")?,
            indexer_head_dim: l.usize("attention.indexer.key_length")?,
            indexer_top_k: l.usize("attention.indexer.top_k")?,
            ngram_size: l.usize("ple.ngram_size")?,
            heads_per_ngram: l.usize("ple.heads_per_ngram")?,
            ple_conv_kernel: l.usize("ple.conv_kernel")?,
            embd_per_layer: l.usize("embedding_length_per_layer")?,
        })
    }

    /// Blocks the indexer may keep, one block per `compress_ratio` tokens.
    pub(crate) fn indexer_blocks(&self) -> usize {
        self.indexer_top_k / self.compress_ratio
    }
}

/// Hyper-connections: `hc` parallel residual streams of width `d` per token,
/// stored stream-major (`x[s*d + j]` is stream `s`, channel `j`).
///
/// Each block (attention, feed-forward) reads a mixed stream and writes back
/// into every stream with its own scatter weight, in place of a layer norm and
/// a plain residual add.
pub(crate) mod hc {
    /// Silu, `x * sigmoid(x)`.
    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    /// Root mean square norm over one stream of width `d`.
    fn rms_norm(stream: &[f32], d: usize, eps: f32) -> Vec<f32> {
        let ms = stream.iter().map(|v| v * v).sum::<f32>() / d as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        stream.iter().map(|v| v * inv).collect()
    }

    /// `out = x * w` for a `rows x cols` row-major weight and a `cols` vector.
    fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
        (0..rows)
            .map(|r| (0..cols).map(|c| w[r * cols + c] * x[c]).sum())
            .collect()
    }

    /// What one block reads from and writes back to the streams.
    pub(crate) struct Mixed {
        /// The mixed stream the block computes on, `d` values.
        pub cur: Vec<f32>,
        /// Scatter weights, one per stream.
        pub inject: Vec<f32>,
    }

    /// Mix the streams into one, as `build_hc_mix` does in llama.cpp.
    ///
    /// `w_norm` is `hc x d` (the per-stream gamma, folded to `1 + w`),
    /// `w_down_inject` is `(low_rank + hc) x (hc * d)` with the down rows first
    /// and the inject rows last, `w_up` is `(hc * d) x low_rank`.
    pub(crate) fn mix(
        x: &[f32],
        w_norm: &[f32],
        w_down_inject: &[f32],
        low_rank: usize,
        w_up: &[f32],
        hc: usize,
        d: usize,
        eps: f32,
    ) -> Mixed {
        // grouped RMSNorm: one reduction per stream, scaled by that stream's gamma
        let mut xn = vec![0.0; hc * d];
        for s in 0..hc {
            let norm = rms_norm(&x[s * d..][..d], d, eps);
            for j in 0..d {
                xn[s * d + j] = norm[j] * w_norm[s * d + j];
            }
        }

        // one matmul for the down projection and the inject rows
        let mut lo = matvec(w_down_inject, low_rank + hc, hc * d, &xn);
        let scale = 1.0 / hc as f32;
        lo.iter_mut().for_each(|v| *v *= scale);
        let inject = lo[low_rank..].to_vec();
        for v in lo.iter_mut().take(low_rank) {
            *v = silu(*v);
        }

        let gate = matvec(w_up, hc * d, low_rank, &lo[..low_rank]);
        let mut cur = vec![0.0; d];
        for s in 0..hc {
            for j in 0..d {
                cur[j] += xn[s * d + j] * sigmoid(gate[s * d + j]);
            }
        }
        cur.iter_mut().for_each(|v| *v *= scale);
        Mixed { cur, inject }
    }

    /// Add a block's output back into every stream, as `build_hc_combine` does:
    /// `residual[s] += 2 * sigmoid(inject[s]) * block_out`.
    pub(crate) fn combine(
        residual: &mut [f32],
        block_out: &[f32],
        inject: &[f32],
        hc: usize,
        d: usize,
    ) {
        for s in 0..hc {
            let w = 2.0 * sigmoid(inject[s]);
            for j in 0..d {
                residual[s * d + j] += w * block_out[j];
            }
        }
    }

    /// Mean of the streams, the hidden state the head and the engram read.
    pub(crate) fn stream_mean(x: &[f32], hc: usize, d: usize) -> Vec<f32> {
        let mut out = vec![0.0; d];
        for s in 0..hc {
            for j in 0..d {
                out[j] += x[s * d + j];
            }
        }
        out.iter_mut().for_each(|v| *v /= hc as f32);
        out
    }
}

/// Qwen Sparse Attention: every QSA layer attends only to the blocks of
/// `compress_ratio` tokens the indexer scores highest, plus the incomplete
/// tail, which is always visible.
pub(crate) mod qsa {
    /// Indices of the `keep` best-scoring blocks, ascending.
    /// Ties go to the lower block index.
    pub(crate) fn select_blocks(scores: &[f32], keep: usize) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..scores.len()).collect();
        idx.sort_by(|&a, &b| {
            scores[b]
                .partial_cmp(&scores[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        idx.truncate(keep.min(scores.len()));
        idx.sort_unstable();
        idx
    }

    /// The blocks a token at `pos` may attend to.
    ///
    /// `selected` are the pooled blocks the indexer kept, `n_full` is how many
    /// complete blocks the sequence has: positions past the last complete
    /// block are the tail and are always visible, as in
    /// `llama-memory-hybrid-idx.cpp`.
    pub(crate) struct Mask<'a> {
        pub kpool: usize,
        pub n_full: usize,
        pub selected: &'a [usize],
    }

    impl Mask<'_> {
        pub(crate) fn visible(&self, pos: usize) -> bool {
            let block = pos / self.kpool;
            block >= self.n_full || self.selected.contains(&block)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{hc, qsa};

    #[test]
    fn select_blocks_takes_the_best_scores() {
        let scores = [0.1, 5.0, 0.2, 4.0, 0.3];
        assert_eq!(qsa::select_blocks(&scores, 2), vec![1, 3]);
        assert_eq!(qsa::select_blocks(&scores, 0), Vec::<usize>::new());
        assert_eq!(qsa::select_blocks(&scores, 99), vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn select_blocks_breaks_ties_by_index() {
        let scores = [1.0, 1.0, 1.0];
        assert_eq!(qsa::select_blocks(&scores, 2), vec![0, 1]);
    }

    #[test]
    fn mask_keeps_selected_blocks_and_the_tail() {
        // 3 complete blocks of 4 tokens, block 1 selected, 2 tail tokens
        let selected = [1usize];
        let m = qsa::Mask {
            kpool: 4,
            n_full: 3,
            selected: &selected,
        };
        assert!(!m.visible(0), "block 0 was not selected");
        assert!(m.visible(4) && m.visible(7), "block 1 is selected");
        assert!(!m.visible(8), "block 2 was not selected");
        assert!(m.visible(12) && m.visible(13), "the tail is always visible");
    }

    #[test]
    fn combine_with_zero_inject_is_a_plain_residual() {
        let (hc_n, d) = (2, 3);
        let mut residual = vec![1.0; hc_n * d];
        let block = [0.5, -1.0, 2.0];
        hc::combine(&mut residual, &block, &[0.0; 2], hc_n, d);
        for s in 0..hc_n {
            for j in 0..d {
                assert_eq!(residual[s * d + j], 1.0 + block[j]);
            }
        }
    }

    #[test]
    fn combine_scatters_by_stream_weight() {
        let (hc_n, d) = (2, 1);
        let mut residual = [0.0, 0.0];
        // sigmoid(0) = 0.5 -> weight 1; a large inject approaches weight 2
        hc::combine(&mut residual, &[1.0], &[0.0, 20.0], hc_n, d);
        assert_eq!(residual[0], 1.0);
        assert!((residual[1] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn mix_of_one_stream_with_identity_gamma_is_half_the_stream() {
        // one stream, d = 2: gamma 1, down rows zero, up rows zero
        // -> gate = 0, sigmoid = 0.5, mixed = mean(xn) * 0.5
        let x = [2.0, 4.0];
        let w_norm = [1.0, 1.0];
        let w_down = [0.0; 4]; // (low_rank + hc) x (hc*d) = 2 x 2
        let w_up = [0.0; 2]; // (hc*d) x low_rank = 2 x 1
        let m = hc::mix(&x, &w_norm, &w_down, 1, &w_up, 1, 2, 1e-6);
        let rms = ((2.0f32.powi(2) + 4.0f32.powi(2)) / 2.0).sqrt();
        assert!((m.cur[0] - 0.5 * 2.0 / rms).abs() < 1e-5);
        assert!((m.cur[1] - 0.5 * 4.0 / rms).abs() < 1e-5);
        assert_eq!(m.inject, vec![0.0]);
    }

    #[test]
    fn mix_injects_from_the_last_rows() {
        // low_rank 1, hc 1, d 2: the last row of w_down_inject is the inject row
        let x = [1.0, 0.0];
        let w_norm = [1.0, 1.0];
        let w_down = [0.0, 0.0, 0.0, 3.0]; // row 0: down, row 1: inject
        let w_up = [0.0, 0.0];
        let m = hc::mix(&x, &w_norm, &w_down, 1, &w_up, 1, 2, 1e-6);
        // xn = [1, 0] (rms 1), inject = 3.0 * xn[1] / hc = 0
        assert_eq!(m.inject, vec![0.0]);
        let m = hc::mix(&[0.0, 2.0], &w_norm, &w_down, 1, &w_up, 1, 2, 1e-6);
        // rms normalizes the mean square to 1: xn = [0, 2/sqrt(2)], inject = 3 * xn[1]
        assert!((m.inject[0] - 3.0 * 2.0f32.sqrt()).abs() < 1e-5);
    }

    #[test]
    fn stream_mean_averages_the_streams() {
        let x = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(hc::stream_mean(&x, 2, 2), vec![2.0, 3.0]);
    }
}
