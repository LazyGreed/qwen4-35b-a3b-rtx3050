//! Qwen Sparse Attention: dense attention over the blocks of `kpool`
//! positions a small indexer scores highest, plus the incomplete tail,
//! which is always visible.

use kinetic_cpu::{matmul, rms_norm};
use kinetic_quant::Matrix;

use super::attention::{Attention, Keep, KvCache, KvType, Rope};
use super::snapshot::BufferMut;
use super::tree::Tree;

/// Indices of the `keep` best-scoring blocks, ascending. Ties go to the
/// lower block index.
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

/// The small attention that scores blocks: one query head per indexer head
/// and one key per position, pooled over a block before it is scored.
pub struct Indexer<'a> {
    pub q: Matrix<'a>,
    pub k: Matrix<'a>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub n_head: usize,
    pub head_dim: usize,
    /// Positions per block.
    pub pool: usize,
    /// Token budget, spent on whole blocks.
    pub top_k: usize,
    pub rope: Rope,
    pub eps: f32,
}

/// The indexer's keys, one per position, and the pooled key of every
/// complete block.
#[derive(Clone, Default)]
pub struct IndexerCache {
    keys: Vec<f32>,
    pooled: Vec<f32>,
    /// Values per key, set by the first store.
    head_dim: usize,
    /// Lengths at the last checkpoint.
    base: Option<(usize, usize)>,
}

impl IndexerCache {
    pub fn checkpoint(&mut self) {
        self.base = Some((self.keys.len(), self.pooled.len()));
    }

    #[cfg(test)]
    pub(crate) fn key_rows(&self) -> usize {
        self.keys.len() / self.head_dim
    }

    #[cfg(test)]
    pub(crate) fn pooled_blocks(&self) -> usize {
        self.pooled.len() / self.head_dim
    }
}

impl Indexer<'_> {
    /// Stores one raw key and pools the block it completes.
    fn store(&self, cache: &mut IndexerCache, key: &[f32]) {
        cache.head_dim = self.head_dim;
        cache.keys.extend_from_slice(key);
        let rows = cache.keys.len() / self.head_dim;
        if rows.is_multiple_of(self.pool) {
            self.pool_block(cache, rows / self.pool - 1);
        }
    }

    /// Mean of a block's raw keys, then the key norm and rotation to the
    /// block's first position, as the reference pools them.
    fn pool_block(&self, cache: &mut IndexerCache, block: usize) {
        let hd = self.head_dim;
        let mut pooled = vec![0.0; hd];
        for k in 0..self.pool {
            for (j, p) in pooled.iter_mut().enumerate() {
                *p += cache.keys[(block * self.pool + k) * hd + j];
            }
        }
        pooled.iter_mut().for_each(|v| *v /= self.pool as f32);
        rms_norm(&mut pooled, &self.k_norm, self.eps);
        let angles = self.rope.angles(block * self.pool);
        self.rope.rotate(&mut pooled, &angles);
        cache.pooled.extend_from_slice(&pooled);
    }

    /// Keeps `rows`, an increasing path through the keys stored since the
    /// checkpoint, and re-pools the blocks they complete.
    fn rollback(&self, cache: &mut IndexerCache, rows: &[usize]) {
        let Some((key_base, pool_base)) = cache.base.take() else {
            return;
        };
        let hd = self.head_dim;
        let mut keys = cache.keys[..key_base].to_vec();
        for &r in rows {
            keys.extend_from_slice(&cache.keys[key_base + r * hd..][..hd]);
        }
        cache.keys = keys;
        cache.pooled.truncate(pool_base);
        let n = cache.keys.len() / hd;
        let mut block = pool_base / hd;
        while (block + 1) * self.pool <= n {
            self.pool_block(cache, block);
            block += 1;
        }
    }

    /// Stores the keys of `h` and returns, per token, the blocks it may
    /// attend to. Complete blocks before the token's own are scored; the
    /// token's own block is part of the always-visible tail.
    pub(crate) fn select(
        &self,
        h: &[f32],
        pos0: usize,
        cache: &mut IndexerCache,
    ) -> Vec<Vec<usize>> {
        let (hd, nh) = (self.head_dim, self.n_head);
        let n = h.len() / self.q.cols;
        let mut q = vec![0.0; n * nh * hd];
        let mut k = vec![0.0; n * hd];
        matmul(&self.q, h, &mut q);
        matmul(&self.k, h, &mut k);

        let mut selected = Vec::with_capacity(n);
        for t in 0..n {
            let pos = pos0 + t;
            let angles = self.rope.angles(pos);
            let heads: Vec<Vec<f32>> = (0..nh)
                .map(|head| {
                    let mut qh = q[(t * nh + head) * hd..][..hd].to_vec();
                    rms_norm(&mut qh, &self.q_norm, self.eps);
                    self.rope.rotate(&mut qh, &angles);
                    qh
                })
                .collect();
            self.store(cache, &k[t * hd..][..hd]);

            let n_full = pos / self.pool;
            let keep = (self.top_k / self.pool).min(n_full);
            if keep == 0 {
                selected.push(Vec::new());
                continue;
            }
            let mut scores = vec![0.0; n_full];
            for (block, score) in scores.iter_mut().enumerate() {
                let pooled = &cache.pooled[block * hd..][..hd];
                let sum: f32 = heads
                    .iter()
                    .map(|qh| {
                        qh.iter()
                            .zip(pooled)
                            .map(|(a, b)| a * b)
                            .sum::<f32>()
                            .max(0.0)
                    })
                    .sum();
                *score = sum / (hd as f32).sqrt();
            }
            selected.push(select_blocks(&scores, keep));
        }
        selected
    }
}

/// QSA: dense attention whose key positions are filtered by the indexer.
pub struct Qsa<'a> {
    pub attention: Attention<'a>,
    pub indexer: Indexer<'a>,
}

/// The attention cache and the indexer's keys.
#[derive(Clone, Default)]
pub struct QsaState {
    pub attention: KvCache,
    indexer: IndexerCache,
}

impl QsaState {
    pub fn checkpoint(&mut self) {
        self.attention.checkpoint();
        self.indexer.checkpoint();
    }

    pub fn buffers(&self) -> Vec<std::borrow::Cow<'_, [f32]>> {
        let IndexerCache { keys, pooled, .. } = &self.indexer;
        vec![
            self.attention.k.values(),
            self.attention.v.values(),
            std::borrow::Cow::Borrowed(keys),
            std::borrow::Cow::Borrowed(pooled),
        ]
    }

    pub fn buffers_mut(&mut self) -> Vec<BufferMut<'_>> {
        let IndexerCache { keys, pooled, .. } = &mut self.indexer;
        vec![
            BufferMut::Store(&mut self.attention.k),
            BufferMut::Store(&mut self.attention.v),
            BufferMut::F32(keys),
            BufferMut::F32(pooled),
        ]
    }
}

impl Qsa<'_> {
    pub fn new_state(&self) -> QsaState {
        QsaState::default()
    }

    /// The length of each buffer of [`QsaState::buffers`] after `pos`
    /// tokens, in the same order.
    pub fn buffer_lens(&self, pos: usize) -> Vec<usize> {
        let kv = self.attention.n_head_kv
            * self.attention.head_dim
            * self.attention.window.map_or(pos, |w| w.min(pos));
        let hd = self.indexer.head_dim;
        vec![kv, kv, hd * pos, hd * (pos / self.indexer.pool)]
    }

    /// Bytes of the state of a sequence `len` tokens long with the
    /// attention cache stored as `k` and `v`.
    pub fn state_bytes_with(&self, len: usize, k: KvType, v: KvType) -> usize {
        let values = self.attention.n_head_kv
            * self.attention.head_dim
            * self.attention.window.map_or(len, |w| w.min(len));
        k.bytes(values)
            + v.bytes(values)
            + (self.indexer.head_dim * len + self.indexer.head_dim * len / self.indexer.pool)
                * size_of::<f32>()
    }

    pub fn forward(
        &self,
        h: &[f32],
        pos0: usize,
        grid: Option<&[[usize; 3]]>,
        tree: Option<&Tree>,
        state: &mut QsaState,
    ) -> Vec<f32> {
        assert!(
            grid.is_none() && tree.is_none(),
            "QSA takes no grid positions or tree batches"
        );
        let n = h.len() / self.attention.q.cols;
        let selected = self.indexer.select(h, pos0, &mut state.indexer);
        let keeps: Vec<Keep> = selected
            .iter()
            .enumerate()
            .map(|(t, sel)| Keep {
                kpool: self.indexer.pool,
                n_full: (pos0 + t) / self.indexer.pool,
                selected: sel,
            })
            .collect();
        let p = self.attention.project(h);
        let mixed = self
            .attention
            .mix(p, n, pos0, grid, tree, &mut state.attention, Some(&keeps));
        super::output(&self.attention.o, &mixed)
    }

    pub fn rollback(&self, state: &mut QsaState, rows: &[usize]) {
        state.attention.rollback(rows, self.attention.window);
        self.indexer.rollback(&mut state.indexer, rows);
    }

    /// Keeps the first `len` positions.
    pub fn truncate(&self, state: &mut QsaState, len: usize) {
        let (kv, hd) = (
            self.attention.n_head_kv * self.attention.head_dim,
            self.indexer.head_dim,
        );
        state.attention.k.truncate(len * kv);
        state.attention.v.truncate(len * kv);
        state.indexer.keys.truncate(len * hd);
        state.indexer.pooled.truncate(len / self.indexer.pool * hd);
    }
}

#[cfg(test)]
mod tests {
    use kinetic_quant::{Matrix, TensorType};

    use super::*;
    use crate::blocks::attention::{Gate, RopeLayout, SharedKv};
    use crate::blocks::tree::Tree;

    const D: usize = 4;
    const HD: usize = 2;

    fn matrix(v: &[f32], rows: usize, cols: usize) -> Matrix<'static> {
        let data: &'static [u8] = Box::leak(
            v.iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<u8>>()
                .into_boxed_slice(),
        );
        Matrix::new(TensorType::F32, data, rows, cols)
    }

    fn qsa() -> Qsa<'static> {
        let rope = Rope {
            dims: HD,
            base: 10_000.0,
            factors: None,
            layout: RopeLayout::Neox,
            mscale: 1.0,
        };
        Qsa {
            attention: Attention {
                q: matrix(&[0.0; 2 * HD * D], 2 * HD, D),
                k: matrix(&[0.0; HD * D], HD, D),
                v: matrix(&[0.0; HD * D], HD, D),
                o: matrix(&[0.0; D * HD], D, HD),
                gate: Gate::None,
                q_bias: None,
                k_bias: None,
                v_bias: None,
                q_norm: None,
                k_norm: None,
                norm_after_rope: false,
                n_head: 1,
                n_head_kv: 1,
                head_dim: HD,
                rope: rope.clone(),
                window: None,
                scale: None,
                v_norm: None,
                shared_kv: SharedKv::No,
                eps: 1e-6,
                folding: None,
            },
            indexer: Indexer {
                q: matrix(&[0.0; HD * D], HD, D),
                k: matrix(&[0.0; HD * D], HD, D),
                q_norm: vec![1.0; HD],
                k_norm: vec![1.0; HD],
                n_head: 1,
                head_dim: HD,
                pool: 2,
                top_k: 2,
                rope,
                eps: 1e-6,
            },
        }
    }

    /// Images give tokens (time, row, column) positions and speculative
    /// decoding branches the batch; QSA supports neither and says so
    /// instead of attending over the wrong cells.
    #[test]
    #[should_panic(expected = "QSA takes no grid positions or tree batches")]
    fn grid_positions_are_rejected() {
        qsa().forward(
            &[0.0; D],
            0,
            Some(&[[0, 0, 0]]),
            None,
            &mut QsaState::default(),
        );
    }

    #[test]
    #[should_panic(expected = "QSA takes no grid positions or tree batches")]
    fn tree_batches_are_rejected() {
        let tree = Tree::new(&[None]);
        qsa().forward(&[0.0; D], 0, None, Some(&tree), &mut QsaState::default());
    }
}
