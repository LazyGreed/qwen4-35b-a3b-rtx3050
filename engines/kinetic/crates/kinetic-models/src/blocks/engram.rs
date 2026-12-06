//! The engram input of Qwen4: token n-grams are hashed into rows of a shared
//! table, and one layer folds the gathered rows into the residual streams
//! through a gated bottleneck and a dilated depthwise convolution.

use std::path::Path;

use kinetic_cpu::{matmul, rms_norm, sigmoid, silu};
use kinetic_quant::{dequantize_row, Matrix, TensorType};

/// Backing store for the shared engram embedding table: either the mapped
/// GGUF slice or a Linux `O_DIRECT` file descriptor that bypasses the OS page
/// cache so multi-gigabyte engram lookups never evict MoE weights from RAM.
pub enum EngramTable<'a> {
    Memory(Matrix<'a>),
    #[cfg(target_os = "linux")]
    Direct {
        file: std::fs::File,
        base_offset: u64,
        ty: TensorType,
        row_bytes: usize,
        fallback: Matrix<'a>,
    },
}

#[cfg(target_os = "linux")]
#[repr(C, align(4096))]
struct AlignedPageBuf([u8; 8192]);

impl<'a> EngramTable<'a> {
    /// Opens an `O_DIRECT` reader when backed by a file on a filesystem that
    /// supports direct I/O; otherwise falls back to the mapped `Matrix`.
    pub fn open_direct_or_memory(
        location: Option<(&Path, u64)>,
        fallback: Matrix<'a>,
    ) -> Self {
        #[cfg(target_os = "linux")]
        if let Some((path, base_offset)) = location {
            let blen = fallback.ty.block_len();
            if fallback.cols.is_multiple_of(blen) {
                let row_bytes = fallback.cols / blen * fallback.ty.block_bytes();
                if row_bytes > 0 && row_bytes <= 4096 {
                    if let Some(direct) =
                        Self::try_open_direct(path, base_offset, fallback, row_bytes)
                    {
                        return direct;
                    }
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = location;
        EngramTable::Memory(fallback)
    }

    #[cfg(target_os = "linux")]
    fn try_open_direct(
        path: &Path,
        base_offset: u64,
        fallback: Matrix<'a>,
        row_bytes: usize,
    ) -> Option<Self> {
        use std::fs::OpenOptions;
        use std::os::unix::fs::{FileExt, OpenOptionsExt};

        // O_DIRECT on Linux x86_64/riscv/loongarch is 0x4000; on aarch64 it is 0x10000.
        #[cfg(target_arch = "aarch64")]
        const O_DIRECT: i32 = 0x10000;
        #[cfg(not(target_arch = "aarch64"))]
        const O_DIRECT: i32 = 0x4000;

        let file = OpenOptions::new()
            .read(true)
            .custom_flags(O_DIRECT)
            .open(path)
            .ok()?;

        // Probe a single aligned 4 KiB read to confirm the filesystem supports O_DIRECT
        // (e.g. tmpfs rejects O_DIRECT with EINVAL).
        let aligned = base_offset & !4095u64;
        let mut buf = AlignedPageBuf([0u8; 8192]);
        let n = file.read_at(&mut buf.0[..4096], aligned).ok()?;
        let delta = (base_offset - aligned) as usize;
        if n < delta + row_bytes.min(4096 - delta) {
            return None;
        }
        Some(EngramTable::Direct {
            file,
            base_offset,
            ty: fallback.ty,
            row_bytes,
            fallback,
        })
    }

    /// True when reads bypass the OS page cache via `O_DIRECT`.
    #[cfg(test)]
    pub fn is_direct(&self) -> bool {
        #[cfg(target_os = "linux")]
        if matches!(self, EngramTable::Direct { .. }) {
            return true;
        }
        false
    }

    /// Dequantizes row `row` into `dst`.
    pub fn dequantize_row(&self, row: usize, dst: &mut [f32]) {
        match self {
            EngramTable::Memory(m) => {
                dequantize_row(m.ty, m.data, row, dst)
                    .expect("the engram table type was checked at load");
            }
            #[cfg(target_os = "linux")]
            EngramTable::Direct {
                file,
                base_offset,
                ty,
                row_bytes,
                fallback,
            } => {
                use std::os::unix::fs::FileExt;
                let off = base_offset + (row as u64) * (*row_bytes as u64);
                let aligned = off & !4095u64;
                let delta = (off - aligned) as usize;
                let read_len = (delta + *row_bytes + 4095) & !4095;
                let mut buf = AlignedPageBuf([0u8; 8192]);
                let mut got = 0usize;
                while got < delta + *row_bytes {
                    match file.read_at(&mut buf.0[got..read_len], aligned + got as u64) {
                        Ok(0) => break,
                        Ok(n) => got += n,
                        Err(_) => {
                            dequantize_row(fallback.ty, fallback.data, row, dst)
                                .expect("the engram table type was checked at load");
                            return;
                        }
                    }
                }
                if got >= delta + *row_bytes {
                    dequantize_row(*ty, &buf.0[delta..delta + *row_bytes], 0, dst)
                        .expect("the engram table type was checked at load");
                } else {
                    dequantize_row(fallback.ty, fallback.data, row, dst)
                        .expect("the engram table type was checked at load");
                }
            }
        }
    }
}

/// One layer's weights for folding the engram rows into the streams.
pub struct EngramLayer<'a> {
    /// From the gathered rows to one key per stream value.
    pub key: Matrix<'a>,
    /// From the gathered rows to one value per stream position.
    pub value: Matrix<'a>,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    /// `conv_kernel` taps per channel of the `hc * d` convolution input.
    pub conv: Vec<f32>,
    pub conv_kernel: usize,
}

/// The shared engram table and the layer that reads it.
pub struct Engram<'a> {
    /// `head_dim` values per row, one row per hashed token id.
    pub table: EngramTable<'a>,
    /// `(ngram - 1) * heads_per_ngram` rows are gathered per token.
    pub n_heads: usize,
    pub head_dim: usize,
    pub ngram: usize,
    pub heads_per_ngram: usize,
    /// The per-gram multipliers and the row range of every head.
    pub multipliers: Vec<u64>,
    pub offsets: Vec<u32>,
    pub vocab_sizes: Vec<u32>,
    /// Tokens that reset the n-gram window, and stand in when the window
    /// reaches past the start of the sequence.
    pub eos: u32,
    /// The one layer the engram applies to.
    pub layer: usize,
    pub module: EngramLayer<'a>,
    /// Residual streams and their width.
    pub hc: usize,
    pub d: usize,
}

/// The tokens and convolution history a sequence carries for the engram.
#[derive(Clone, Default)]
pub struct EngramState {
    /// Every token run so far, for the n-gram window.
    tokens: Vec<u32>,
    /// The convolution history, oldest first: at most `hist` rows of
    /// `hc * d` values.
    conv: Vec<f32>,
    journal: Option<Journal>,
}

/// What a checkpoint recorded to undo the rows run after it.
#[derive(Clone)]
struct Journal {
    tokens: usize,
    conv: Vec<f32>,
    new_tokens: Vec<u32>,
    conv_rows: Vec<Vec<f32>>,
}

impl EngramState {
    /// Whether the state holds any token or convolution history.
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty() && self.conv.is_empty()
    }

    /// Starts recording changes so [`EngramState::rollback`] can undo them.
    pub fn checkpoint(&mut self) {
        self.journal = Some(Journal {
            tokens: self.tokens.len(),
            conv: self.conv.clone(),
            new_tokens: Vec::new(),
            conv_rows: Vec::new(),
        });
    }

    /// Keeps `rows`, an increasing path through the rows run since the
    /// checkpoint, and drops the rest.
    pub fn rollback(&mut self, rows: &[usize], hist: usize) {
        let Some(j) = self.journal.take() else {
            return;
        };
        self.tokens.truncate(j.tokens);
        self.conv = j.conv;
        for &r in rows {
            self.tokens.push(j.new_tokens[r]);
            push_history(&mut self.conv, &j.conv_rows[r], hist);
        }
    }
}

/// Appends `row` to a history of at most `rows` rows, dropping the oldest.
/// A short history is padded with zeros at its front, as a fresh state is.
fn push_history(history: &mut Vec<f32>, row: &[f32], rows: usize) {
    if rows == 0 {
        return;
    }
    let full = rows * row.len();
    if history.len() < full {
        let mut padded = vec![0.0; full - history.len()];
        padded.extend_from_slice(history);
        *history = padded;
    }
    history.extend_from_slice(row);
    let excess = history.len() - full;
    history.drain(..excess);
}

/// One dilated depthwise convolution step: `out[c] = silu(sum_k w[k, c] *
/// padded[k * dilation, c])`, where padded is the history followed by `row`.
fn conv_step(
    weights: &[f32],
    kernel: usize,
    dilation: usize,
    history: &[f32],
    row: &[f32],
) -> Vec<f32> {
    let channels = row.len();
    let hist = history.len() / channels;
    (0..channels)
        .map(|c| {
            let mut acc = 0.0;
            for k in 0..kernel {
                let at = k * dilation;
                let v = if at < hist {
                    history[at * channels + c]
                } else {
                    row[c]
                };
                acc += weights[c * kernel + k] * v;
            }
            silu(acc)
        })
        .collect()
}

/// The `ngram` tokens ending at `at`, newest first. A window that reaches
/// past the start of the sequence, or across an EOS, reads EOS; the token
/// itself is never cut by its own EOS.
fn context(tokens: &[u32], at: usize, ngram: usize, eos: u32) -> Vec<u32> {
    let mut ctx = vec![eos; ngram];
    ctx[0] = tokens[at];
    let mut cut = false;
    for (s, slot) in ctx.iter_mut().enumerate().skip(1) {
        let prev = tokens.get(at.wrapping_sub(s)).copied().filter(|_| at >= s);
        cut = cut || prev.is_none() || prev == Some(eos);
        *slot = if cut { eos } else { prev.unwrap_or(eos) };
    }
    ctx
}

/// Rows of the shared table a token gathers: for every n-gram length `n`,
/// the multiplied tokens are xored together and each head of that length
/// takes one modulo of it into its own range of rows.
fn hash_rows(
    ctx: &[u32],
    ngram: usize,
    per_gram: usize,
    multipliers: &[u64],
    offsets: &[u32],
    vocab_sizes: &[u32],
) -> Vec<u32> {
    let mut rows = vec![0; (ngram - 1) * per_gram];
    for n in 2..=ngram {
        let mut mixed = (ctx[0] as u64).wrapping_mul(multipliers[0]);
        for j in 1..n {
            mixed ^= (ctx[j] as u64).wrapping_mul(multipliers[j]);
        }
        let base = (n - 2) * per_gram;
        for g in 0..per_gram {
            let h = base + g;
            rows[h] = (mixed % vocab_sizes[h] as u64 + offsets[h] as u64) as u32;
        }
    }
    rows
}

impl Engram<'_> {
    /// Rows of the convolution history the block keeps.
    pub fn history_rows(&self) -> usize {
        (self.module.conv_kernel - 1) * self.ngram
    }

    /// The table rows one token gathers, from its n-gram window.
    fn rows(&self, ctx: &[u32]) -> Vec<u32> {
        hash_rows(
            ctx,
            self.ngram,
            self.heads_per_ngram,
            &self.multipliers,
            &self.offsets,
            &self.vocab_sizes,
        )
    }

    /// Adds the engram input of `tokens`, which start at position
    /// `pos0`, to the `hc` streams of `x`, and records their convolution
    /// history in `state`.
    pub fn apply(
        &self,
        x: &mut [f32],
        tokens: &[u32],
        pos0: usize,
        state: &mut EngramState,
        eps: f32,
    ) {
        let (hc, d, hd, nh) = (self.hc, self.d, self.head_dim, self.n_heads);
        let n = x.len() / (hc * d);
        assert_eq!(tokens.len(), n, "one token per engram row");
        assert_eq!(state.tokens.len(), pos0, "engram history lags the position");

        let start = state.tokens.len();
        state.tokens.extend_from_slice(tokens);
        if let Some(j) = &mut state.journal {
            j.new_tokens.extend_from_slice(tokens);
        }

        let mut emb = vec![0.0; n * nh * hd];
        for t in 0..n {
            let ctx = context(&state.tokens, start + t, self.ngram, self.eos);
            for (h, row) in self.rows(&ctx).into_iter().enumerate() {
                let dst = &mut emb[(t * nh + h) * hd..][..hd];
                self.table.dequantize_row(row as usize, dst);
            }
        }

        let module = &self.module;
        let mut key = vec![0.0; n * hc * d];
        let mut value = vec![0.0; n * d];
        matmul(&module.key, &emb, &mut key);
        matmul(&module.value, &emb, &mut value);

        let scale = 1.0 / (d as f32).sqrt();
        let hist = self.history_rows();
        let hc_dim = hc * d;
        for t in 0..n {
            let row = &mut x[t * hc * d..][..hc * d];
            let mut gated = vec![0.0; hc_dim];
            for s in 0..hc {
                let mut k = key[t * hc_dim + s * d..][..d].to_vec();
                rms_norm(&mut k, &module.norm_key[s * d..][..d], eps);
                let mut q = row[s * d..][..d].to_vec();
                rms_norm(&mut q, &module.norm_query[s * d..][..d], eps);
                let dot: f32 = k.iter().zip(&q).map(|(a, b)| a * b).sum();
                let score = dot * scale;
                let mag = score.abs().max(1e-6).sqrt();
                let gate = sigmoid(score.signum() * mag);
                for (j, g) in gated[s * d..][..d].iter_mut().enumerate() {
                    *g = value[t * d + j] * gate;
                }
            }

            let mut normalized = gated.clone();
            for s in 0..hc {
                rms_norm(
                    &mut normalized[s * d..][..d],
                    &module.norm_conv[s * d..][..d],
                    eps,
                );
            }
            if let Some(j) = &mut state.journal {
                j.conv_rows.push(normalized.clone());
            }
            push_history(&mut state.conv, &normalized, hist);

            let conv = conv_step(
                &module.conv,
                module.conv_kernel,
                self.ngram,
                &state.conv,
                &normalized,
            );
            row.iter_mut()
                .zip(gated.iter().zip(&conv))
                .for_each(|(x, (g, c))| *x += g + c);
        }
    }
}

#[cfg(test)]
mod tests {
    use kinetic_quant::{Matrix, TensorType};

    use super::*;

    #[test]
    fn ngram_hashes_match_hand_computed_rows() {
        let (ngram, per_gram) = (3, 2);
        let multipliers = [2u64, 3, 5];
        let offsets = [0u32, 10, 100, 1000];
        let vocab = [7u32, 11, 13, 17];
        // ctx = [4, 5, 6]
        // n=2: 4*2 ^ 5*3 = 8 ^ 15 = 7   -> 7%7+0 = 0, 7%11+10 = 17
        // n=3: 7 ^ 6*5 = 7 ^ 30 = 25   -> 25%13+100 = 112, 25%17+1000 = 1008
        assert_eq!(
            hash_rows(&[4, 5, 6], ngram, per_gram, &multipliers, &offsets, &vocab),
            [0, 17, 112, 1008]
        );
    }

    fn matrix(v: &[f32], rows: usize, cols: usize) -> Matrix<'static> {
        let data: &'static [u8] = Box::leak(
            v.iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<u8>>()
                .into_boxed_slice(),
        );
        Matrix::new(TensorType::F32, data, rows, cols)
    }

    #[test]
    fn apply_gathers_hashes_and_folds_them_into_the_stream() {
        // one stream of two values, one head, a bigram window
        let engram = Engram {
            table: EngramTable::Memory(matrix(&[1.0, 0.0, 0.0, 1.0], 2, 2)),
            n_heads: 1,
            head_dim: 2,
            ngram: 2,
            heads_per_ngram: 1,
            multipliers: vec![1, 1],
            offsets: vec![0],
            vocab_sizes: vec![2],
            eos: u32::MAX,
            layer: 0,
            module: EngramLayer {
                key: matrix(&[1.0, 0.0, 0.0, 1.0], 2, 2),
                value: matrix(&[1.0, 0.0, 0.0, 1.0], 2, 2),
                norm_key: vec![1.0; 2],
                norm_query: vec![1.0; 2],
                norm_conv: vec![1.0; 2],
                conv: vec![0.0; 2],
                conv_kernel: 1,
            },
            hc: 1,
            d: 2,
        };
        let mut state = EngramState {
            tokens: vec![0],
            ..EngramState::default()
        };
        let mut x = [1.0, 1.0];
        // the bigram [0, 1] hashes to 1, gathering table row 1 = [0, 1]
        engram.apply(&mut x, &[1], 1, &mut state, 1e-6);
        // key = [0, sqrt(2)], query = [1, 1], score = 1, gate = sigmoid(1)
        let gate = 1.0 / (1.0 + (-1.0f32).exp());
        // value = [0, 1], so the gated value is [0, gate]
        assert!((x[0] - 1.0).abs() < 1e-6);
        assert!((x[1] - (1.0 + gate)).abs() < 1e-6);
        assert_eq!(state.tokens, [0, 1]);
    }

    #[test]
    fn convolution_taps_are_oldest_first_per_channel() {
        // two channels, two taps, dilation 1: w[c * kernel + k]
        let weights = [1.0, 2.0, 3.0, 4.0];
        let history = [10.0, 20.0];
        let row = [1.0, 2.0];
        let out = super::conv_step(&weights, 2, 1, &history, &row);
        // channel 0: silu(1*10 + 2*1) = silu(12)
        // channel 1: silu(3*20 + 4*2) = silu(68)
        let silu = |x: f32| x / (1.0 + (-x).exp());
        assert!((out[0] - silu(12.0)).abs() < 1e-6);
        assert!((out[1] - silu(68.0)).abs() < 1e-6);
    }

    #[test]
    fn eos_cuts_the_window_and_missing_tokens_read_as_eos() {
        const EOS: u32 = 3;
        // the token's own EOS does not cut its context
        assert_eq!(context(&[1, 2, 3], 2, 3, EOS), [3, 2, 1]);
        // an earlier EOS resets everything before it
        assert_eq!(context(&[1, 3, 4], 2, 3, EOS), [4, 3, 3]);
        // reaching past the start reads EOS
        assert_eq!(context(&[7, 8], 1, 4, EOS), [8, 7, 3, 3]);
    }

    #[test]
    fn direct_table_matches_memory_table_bit_for_bit() {
        // Build a 200-row F32 table (64 dims = 256 bytes/row = 51,200 bytes)
        // starting at an unaligned base offset (128 bytes) so rows straddle
        // 4 KiB sector boundaries.
        let (rows, cols, base_off) = (200usize, 64usize, 128usize);
        let mut raw = vec![0u8; base_off + rows * cols * 4];
        for r in 0..rows {
            for c in 0..cols {
                let v = (r as f32) * 0.25 - (c as f32) * 0.125;
                let off = base_off + (r * cols + c) * 4;
                raw[off..off + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        // Write to a real disk path (not tmpfs) so O_DIRECT activates on Linux.
        let path = std::env::current_dir()
            .unwrap()
            .join(format!(".engram_direct_test_{}.bin", std::process::id()));
        std::fs::write(&path, &raw).unwrap();
        let mem = Matrix::new(TensorType::F32, &raw[base_off..], rows, cols);
        let table = EngramTable::open_direct_or_memory(Some((&path, base_off as u64)), mem);
        #[cfg(target_os = "linux")]
        assert!(table.is_direct(), "expected O_DIRECT on disk-backed test file");
        for r in [0, 1, 15, 16, 17, 127, 199] {
            let mut got = vec![0.0f32; cols];
            let mut want = vec![0.0f32; cols];
            table.dequantize_row(r, &mut got);
            dequantize_row(TensorType::F32, &raw[base_off..], r, &mut want).unwrap();
            assert_eq!(got, want, "row {r} mismatch");
        }
        let _ = std::fs::remove_file(&path);
    }
}
