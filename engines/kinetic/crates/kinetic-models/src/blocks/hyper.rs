//! Hyper-connections: several parallel residual streams per token, mixed
//! into the one stream a block computes on and scattered back afterwards,
//! in place of a layer norm and a plain residual add.

use kinetic_cpu::{matmul, rms_norm, sigmoid, silu};
use kinetic_quant::Matrix;

/// The weights of one hyper-connection block.
pub struct Hyper<'a> {
    /// Grouped RMS gamma, `hc` streams of `d` values each.
    pub norm: Vec<f32>,
    /// The down projection followed by the inject rows, `hc * d` inputs.
    pub down_inject: Matrix<'a>,
    /// Maps the low-rank stream back to `hc * d` gate values.
    pub up: Matrix<'a>,
    pub low_rank: usize,
    /// Parallel residual streams.
    pub hc: usize,
    /// Whether the block scatters back with its own weights; the final
    /// mixer only reads a stream.
    pub inject: bool,
}

/// What one hyper-connection block reads from the streams.
pub struct Mixed {
    /// The mixed stream the block computes on, `d` values per row.
    pub stream: Vec<f32>,
    /// Scatter weight per stream and row.
    pub inject: Vec<f32>,
}

impl Hyper<'_> {
    /// The width of one stream.
    pub fn width(&self) -> usize {
        self.norm.len() / self.hc
    }

    /// Mix the streams of every row of `x` into one, as `build_hc_mix` does.
    pub fn mix(&self, x: &[f32], eps: f32) -> Mixed {
        let (hc, d, lr) = (self.hc, self.width(), self.low_rank);
        let n = x.len() / (hc * d);
        assert_eq!(x.len(), n * hc * d, "streams must cover the batch");

        // grouped RMSNorm: one reduction per stream, scaled by its gamma
        let mut xn = x.to_vec();
        for row in xn.chunks_exact_mut(hc * d) {
            for s in 0..hc {
                rms_norm(&mut row[s * d..][..d], &self.norm[s * d..][..d], eps);
            }
        }

        // one matmul for the down projection and the inject rows
        let rows = lr + hc * usize::from(self.inject);
        let mut lo = vec![0.0; n * rows];
        matmul(&self.down_inject, &xn, &mut lo);
        let scale = 1.0 / hc as f32;
        lo.iter_mut().for_each(|v| *v *= scale);
        let mut down = vec![0.0; n * lr];
        let mut inject = vec![0.0; n * hc];
        for (r, row) in lo.chunks_exact(rows).enumerate() {
            down[r * lr..][..lr].copy_from_slice(&row[..lr]);
            if self.inject {
                inject[r * hc..][..hc].copy_from_slice(&row[lr..]);
            }
        }
        down.iter_mut().for_each(|v| *v = silu(*v));

        let mut gate = vec![0.0; n * hc * d];
        matmul(&self.up, &down, &mut gate);
        let mut stream = vec![0.0; n * d];
        for r in 0..n {
            for s in 0..hc {
                for j in 0..d {
                    let i = r * hc * d + s * d + j;
                    stream[r * d + j] += xn[i] * sigmoid(gate[i]);
                }
            }
        }
        stream.iter_mut().for_each(|v| *v *= scale);
        Mixed { stream, inject }
    }

    /// Add a block's output to every stream, as `build_hc_combine` does:
    /// `residual[s] += 2 * sigmoid(inject[s]) * out`.
    pub fn combine(&self, residual: &mut [f32], out: &[f32], inject: &[f32]) {
        let (hc, d) = (self.hc, self.width());
        let n = out.len() / d;
        assert_eq!(residual.len(), n * hc * d, "streams must cover the batch");
        for r in 0..n {
            for s in 0..hc {
                let w = 2.0 * sigmoid(inject[r * hc + s]);
                for j in 0..d {
                    residual[r * hc * d + s * d + j] += w * out[r * d + j];
                }
            }
        }
    }

    /// Mean of the streams, the hidden state the head and per-layer inputs
    /// read.
    #[cfg(test)]
    pub fn stream_mean(x: &[f32], hc: usize, d: usize) -> Vec<f32> {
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
