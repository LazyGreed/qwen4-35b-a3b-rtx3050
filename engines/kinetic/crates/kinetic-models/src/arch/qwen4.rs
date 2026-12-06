//! Qwen4: gated delta-rule linear attention and Qwen Sparse Attention under
//! hyper-connections, with an n-gram engram input and a mixture-of-experts
//! feed-forward. The GGUF architecture name is `qwen4exp`.
//!
//! Port status (see docs/qwen4-port.md):
//! - [x] hyper-connection stream mixing and scatter
//! - [x] QSA block selection (top-k pooled blocks, tail always visible)
//! - [x] layer stack: 3 Gated DeltaNet + 1 QSA per stage, hyper-connected
//! - [x] QSA indexer cache and block mask in the attention block
//! - [x] engram input (`per_layer_token_embd`, n-gram hashing, per-layer conv)
//! - [x] prediction block (MTP) on the CPU
//! - [ ] 4-bit KV storage

use super::{moe, Basics, Family, Stack};
use crate::blocks::{
    Attention, DeltaNet, Engram, EngramLayer, Gate, Hyper, Indexer, Mixer, OutputGate, Qsa, Rope,
    RopeLayout, SharedKv,
};
use crate::loader::Loader;
use crate::model::{Layer, Mtp};
use crate::LoadError;

pub(crate) const NAMES: &[&str] = &["qwen4exp", "qwen4"];

pub(crate) const FAMILY: Family = Family {
    output_norm: None,
    ..Family::decoder(NAMES, build)
};

/// Everything Qwen4 reads from the GGUF header beyond the common keys.
/// Field names follow the llama.cpp hparams, the GGUF keys are quoted.
#[allow(dead_code)] // the engram and expert widths claim header keys for later slices
pub(crate) struct Hparams {
    /// `block_count`, including any prediction block.
    pub n_layer: usize,
    /// `nextn_predict_layers`.
    pub n_mtp: usize,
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
    /// `rope.dimension_count` and `rope.freq_base`.
    pub rope_dims: usize,
    pub rope_base: f32,
    /// `attention.compress_ratios`: tokens per QSA pool, 0 on GDN layers.
    pub compress_ratio: usize,
    /// `attention.indexer.head_count`.
    pub indexer_n_head: usize,
    /// `attention.indexer.key_length`.
    pub indexer_head_dim: usize,
    /// `attention.indexer.top_k`: token budget the indexer may attend to.
    pub indexer_top_k: usize,
    /// `ssm.time_step_rank`, `ssm.group_count`, `ssm.state_size`,
    /// `ssm.inner_size`, `ssm.conv_kernel`.
    pub ssm_rank: usize,
    pub ssm_group: usize,
    pub ssm_state: usize,
    pub ssm_inner: usize,
    pub ssm_conv: usize,
    /// Expert and dense feed-forward widths.
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    /// `full_attention_interval`, when the file does not list the recurrent
    /// layers itself.
    pub interval: usize,
    /// `ple.ngram_size`, `ple.heads_per_ngram`, `ple.conv_kernel`,
    /// `embedding_length_per_layer` for the engram input.
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ple_conv_kernel: usize,
    pub embd_per_layer: usize,
    /// `ple.layers`: the layers the engram input applies to.
    pub ple_layers: Vec<usize>,
    /// `ple.eos_token_id` and `ple.image_token_id`.
    pub ple_eos: u32,
    pub ple_image: u32,
    /// `ple.layer_multipliers`, `ple.head_offsets`, `ple.head_vocab_sizes`.
    pub layer_multipliers: Vec<u64>,
    pub head_offsets: Vec<u32>,
    pub head_vocab_sizes: Vec<u32>,
}

impl Hparams {
    pub(crate) fn read(l: &Loader) -> Result<Self, LoadError> {
        let n_layer = l.usize("block_count")?;
        let ratios = l.usizes("attention.compress_ratios", n_layer)?;
        let mut qsa = ratios.iter().copied().filter(|r| *r != 0);
        let compress_ratio = qsa
            .next()
            .ok_or_else(|| LoadError("Qwen4 without a QSA layer".into()))?;
        if let Some(other) = qsa.find(|r| *r != compress_ratio) {
            return Err(LoadError(format!(
                "QSA layers must share one compress ratio, got {compress_ratio} and {other}"
            )));
        }
        let n_ff_exp = match l.header().arch_key("expert_feed_forward_length") {
            Some(_) => l
                .usizes("expert_feed_forward_length", n_layer)?
                .first()
                .copied()
                .unwrap_or(0),
            None => 0,
        };
        let ple_layers = match l.header().arch_key("ple.layers") {
            Some(_) => {
                let len = l.hparam("ple.layers")?.as_array().map_or(0, |a| a.len());
                l.array("ple.layers", len, |v| v.as_u64().map(|n| n as usize))?
            }
            None => Vec::new(),
        };
        let (
            ngram_size,
            heads_per_ngram,
            ple_conv_kernel,
            embd_per_layer,
            ple_eos,
            ple_image,
            layer_multipliers,
            head_offsets,
            head_vocab_sizes,
        ) = if ple_layers.is_empty() {
            (0, 0, 0, 0, 0, 0, Vec::new(), Vec::new(), Vec::new())
        } else {
            let ngram_size = l.usize("ple.ngram_size")?;
            let heads_per_ngram = l.usize("ple.heads_per_ngram")?;
            let n_heads = (ngram_size - 1) * heads_per_ngram;
            let ple_eos = l.usize("ple.eos_token_id")? as u32;
            (
                ngram_size,
                heads_per_ngram,
                l.usize("ple.conv_kernel")?,
                l.usize("embedding_length_per_layer_input")?,
                ple_eos,
                l.usize_or("ple.image_token_id", ple_eos as usize)? as u32,
                l.array("ple.layer_multipliers", ngram_size, |v| v.as_u64())?,
                l.array("ple.head_offsets", n_heads, |v| {
                    v.as_u64().map(|n| n as u32)
                })?,
                l.array("ple.head_vocab_sizes", n_heads, |v| {
                    v.as_u64().map(|n| n as u32)
                })?,
            )
        };
        Ok(Hparams {
            n_layer,
            n_mtp: l.usize_or("nextn_predict_layers", 0)?,
            hc: l.usize("hyper_connection.count")?,
            hc_low_rank: l.usize("hyper_connection.low_rank")?,
            n_head: l.usize("attention.head_count")?,
            n_head_kv: l.usize("attention.head_count_kv")?,
            head_dim: l.usize("attention.key_length")?,
            rope_dims: l.usize("rope.dimension_count")?,
            rope_base: l.f32("rope.freq_base")?,
            compress_ratio,
            indexer_n_head: l.usize("attention.indexer.head_count")?,
            indexer_head_dim: l.usize("attention.indexer.key_length")?,
            indexer_top_k: l.usize("attention.indexer.top_k")?,
            ssm_rank: l.usize("ssm.time_step_rank")?,
            ssm_group: l.usize("ssm.group_count")?,
            ssm_state: l.usize("ssm.state_size")?,
            ssm_inner: l.usize("ssm.inner_size")?,
            ssm_conv: l.usize("ssm.conv_kernel")?,
            n_expert: l.usize_or("expert_count", 0)?,
            n_expert_used: l.usize_or("expert_used_count", 0)?,
            n_ff: l.usize_or("feed_forward_length", 0)?,
            n_ff_exp,
            n_ff_shexp: l.usize_or("expert_shared_feed_forward_length", 0)?,
            interval: l.usize_or("full_attention_interval", 4)?,
            ngram_size,
            heads_per_ngram,
            ple_conv_kernel,
            embd_per_layer,
            ple_layers,
            ple_eos,
            ple_image,
            layer_multipliers,
            head_offsets,
            head_vocab_sizes,
        })
    }

    /// Which layers are Gated DeltaNet rather than QSA.
    fn recurrent(&self, l: &Loader) -> Result<Vec<bool>, LoadError> {
        match l.header().arch_key("attention.recurrent_layers") {
            Some(_) => Ok(l.array("attention.recurrent_layers", self.n_layer, |v| {
                v.as_bool().or_else(|| v.as_u64().map(|n| n != 0))
            })?),
            None => Ok((0..self.n_layer)
                .map(|i| is_recurrent(i, self.n_layer, self.n_mtp, self.interval))
                .collect()),
        }
    }
}

/// The default layer pattern: linear attention everywhere except every
/// `interval`-th layer, and none in the prediction block.
fn is_recurrent(i: usize, n_layer: usize, n_mtp: usize, interval: usize) -> bool {
    i < n_layer.saturating_sub(n_mtp) && !(i + 1).is_multiple_of(interval)
}

fn build<'a>(l: &Loader<'a>, b: &Basics) -> Result<Stack<'a>, LoadError> {
    let hp = Hparams::read(l)?;
    let n_main = hp.n_layer - hp.n_mtp;
    let recurrent = hp.recurrent(l)?;
    let engram = engram(l, &hp, b, &recurrent)?;
    let layers = (0..n_main)
        .map(|i| layer(l, i, &hp, b, recurrent[i]))
        .collect::<Result<Vec<_>, _>>()?;
    let d = b.d;
    let mtp = match hp.n_mtp {
        0 => None,
        1 => {
            let i = n_main;
            let t = |s: &str| format!("blk.{i}.nextn.{s}");
            Some(Mtp {
                eh_proj: l.matrix(&t("eh_proj.weight"), 2 * d, d)?,
                embd_norm: l.vector(&t("enorm.weight"), d)?,
                hidden_norm: l.vector(&t("hnorm.weight"), hp.hc * d)?,
                layer: layer(l, i, &hp, b, recurrent[i])?,
                head_norm: Vec::new(),
                head_hyper: Some(Hyper {
                    norm: l.vector(&t("hc_head_norm.weight"), hp.hc * d)?,
                    down_inject: l.matrix(&t("hc_head_down.weight"), hp.hc * d, hp.hc_low_rank)?,
                    up: l.matrix(&t("hc_head_up.weight"), hp.hc_low_rank, hp.hc * d)?,
                    low_rank: hp.hc_low_rank,
                    hc: hp.hc,
                    inject: false,
                }),
                streams: hp.hc,
            })
        }
        n => {
            return Err(LoadError(format!(
                "{n} prediction blocks are not supported"
            )))
        }
    };
    let head_hyper = Hyper {
        norm: l.vector("output_hc_norm.weight", hp.hc * d)?,
        down_inject: l.matrix("output_hc_down.weight", hp.hc * d, hp.hc_low_rank)?,
        up: l.matrix("output_hc_up.weight", hp.hc_low_rank, hp.hc * d)?,
        low_rank: hp.hc_low_rank,
        hc: hp.hc,
        inject: false,
    };
    Ok(Stack {
        layers,
        mtp,
        per_layer: None,
        engram,
        network: None,
        streams: hp.hc,
        head_hyper: Some(head_hyper),
    })
}

fn hyper<'a>(
    l: &Loader<'a>,
    i: usize,
    hp: &Hparams,
    d: usize,
    block: &str,
) -> Result<Hyper<'a>, LoadError> {
    let t = |s: &str| format!("blk.{i}.{block}_{s}.weight");
    Ok(Hyper {
        norm: l.vector(&t("norm"), hp.hc * d)?,
        down_inject: l.matrix(&t("down_inject"), hp.hc * d, hp.hc_low_rank + hp.hc)?,
        up: l.matrix(&t("up"), hp.hc_low_rank, hp.hc * d)?,
        low_rank: hp.hc_low_rank,
        hc: hp.hc,
        inject: true,
    })
}

/// The engram input: the shared hashed table and the one layer that folds it
/// into the streams.
fn engram<'a>(
    l: &Loader<'a>,
    hp: &Hparams,
    b: &Basics,
    recurrent: &[bool],
) -> Result<Option<Engram<'a>>, LoadError> {
    let [i] = hp.ple_layers[..] else {
        return match hp.ple_layers.len() {
            0 => Ok(None),
            n => Err(LoadError(format!(
                "{n} engram layers are not supported, only one"
            ))),
        };
    };
    if !recurrent.get(i).copied().unwrap_or(false) {
        return Err(LoadError(format!(
            "engram layer {i} is not a linear attention layer"
        )));
    }
    let (d, hc) = (b.d, hp.hc);
    let t = |s: &str| format!("blk.{i}.{s}");
    let table = l
        .header()
        .tensor("per_layer_token_embd.weight")
        .ok_or_else(|| LoadError("missing tensor per_layer_token_embd.weight".into()))?;
    let rows = *table
        .dims
        .get(1)
        .ok_or_else(|| LoadError("per_layer_token_embd.weight is not 2-D".into()))?;
    let table = l.matrix(
        "per_layer_token_embd.weight",
        hp.embd_per_layer,
        rows as usize,
    )?;
    let mut probe = vec![0.0; hp.embd_per_layer];
    kinetic_quant::dequantize_row(table.ty, table.data, 0, &mut probe)
        .map_err(|e| LoadError(format!("per_layer_token_embd.weight: {e}")))?;
    let table = crate::blocks::EngramTable::open_direct_or_memory(
        l.tensor_location("per_layer_token_embd.weight"),
        table,
    );
    Ok(Some(Engram {
        table,
        n_heads: (hp.ngram_size - 1) * hp.heads_per_ngram,
        head_dim: hp.embd_per_layer,
        ngram: hp.ngram_size,
        heads_per_ngram: hp.heads_per_ngram,
        multipliers: hp.layer_multipliers.clone(),
        offsets: hp.head_offsets.clone(),
        vocab_sizes: hp.head_vocab_sizes.clone(),
        eos: hp.ple_eos,
        layer: i,
        module: EngramLayer {
            key: l.matrix(&t("ple_key.weight"), d, hc * d)?,
            value: l.matrix(&t("ple_value.weight"), d, d)?,
            norm_key: l.vector(&t("ple_norm_key.weight"), hc * d)?,
            norm_query: l.vector(&t("ple_norm_query.weight"), hc * d)?,
            norm_conv: l.vector(&t("ple_norm_conv.weight"), hc * d)?,
            conv: l.vector(&t("ple_conv1d.weight"), hp.ple_conv_kernel * hc * d)?,
            conv_kernel: hp.ple_conv_kernel,
        },
        hc,
        d,
    }))
}

fn layer<'a>(
    l: &Loader<'a>,
    i: usize,
    hp: &Hparams,
    b: &Basics,
    recurrent: bool,
) -> Result<Layer<'a>, LoadError> {
    let t = |s: &str| format!("blk.{i}.{s}");
    let d = b.d;
    let mixer = if recurrent {
        Mixer::DeltaNet(delta_net(l, i, hp, b)?)
    } else {
        Mixer::Qsa(Box::new(qsa(l, i, hp, b)?))
    };
    let (ffn, experts) = if l.header().tensor(&t("ffn_gate_inp.weight")).is_some() {
        let n_ff = if hp.n_ff_shexp > 0 {
            hp.n_ff_shexp
        } else {
            hp.n_ff
        };
        (
            moe::shared(l, i, d, n_ff)?,
            Some(moe::routed(l, i, d, hp.n_ff_exp)?),
        )
    } else {
        (Some(l.swiglu(i, d, hp.n_ff)?), None)
    };
    Ok(Layer {
        mixer_norm: None,
        mixer,
        mixer_out_norm: None,
        ffn_norm: None,
        ffn,
        experts,
        ffn_out_norm: None,
        hyper_mixer: Some(hyper(l, i, hp, d, "hc_attn")?),
        hyper_ffn: Some(hyper(l, i, hp, d, "hc_ffn")?),
        residual_scale: None,
        output_scale: None,
    })
}

fn rope(hp: &Hparams) -> Rope {
    Rope {
        dims: hp.rope_dims,
        base: hp.rope_base,
        factors: None,
        layout: RopeLayout::Neox,
        mscale: 1.0,
    }
}

fn qsa<'a>(l: &Loader<'a>, i: usize, hp: &Hparams, b: &Basics) -> Result<Qsa<'a>, LoadError> {
    let t = |s: &str| format!("blk.{i}.{s}");
    let (d, hd) = (b.d, hp.head_dim);
    let attention = Attention {
        q: l.matrix(&t("attn_q.weight"), d, 2 * hp.n_head * hd)?,
        k: l.matrix(&t("attn_k.weight"), d, hp.n_head_kv * hd)?,
        v: l.matrix(&t("attn_v.weight"), d, hp.n_head_kv * hd)?,
        o: l.matrix(&t("attn_output.weight"), hp.n_head * hd, d)?,
        gate: Gate::Interleaved,
        q_bias: None,
        k_bias: None,
        v_bias: None,
        q_norm: Some(l.vector(&t("attn_q_norm.weight"), hd)?),
        k_norm: Some(l.vector(&t("attn_k_norm.weight"), hd)?),
        norm_after_rope: false,
        n_head: hp.n_head,
        n_head_kv: hp.n_head_kv,
        head_dim: hd,
        rope: rope(hp),
        window: None,
        scale: None,
        v_norm: None,
        shared_kv: SharedKv::No,
        eps: b.eps,
        folding: None,
    };
    let indexer = Indexer {
        q: l.matrix(
            &t("indexer.q_proj.weight"),
            d,
            hp.indexer_n_head * hp.indexer_head_dim,
        )?,
        k: l.matrix(&t("indexer.k_proj.weight"), d, hp.indexer_head_dim)?,
        q_norm: l.vector(&t("indexer.q_norm.weight"), hp.indexer_head_dim)?,
        k_norm: l.vector(&t("indexer.k_norm.weight"), hp.indexer_head_dim)?,
        n_head: hp.indexer_n_head,
        head_dim: hp.indexer_head_dim,
        pool: hp.compress_ratio,
        top_k: hp.indexer_top_k,
        rope: rope(hp),
        eps: b.eps,
    };
    Ok(Qsa { attention, indexer })
}

fn delta_net<'a>(
    l: &Loader<'a>,
    i: usize,
    hp: &Hparams,
    b: &Basics,
) -> Result<DeltaNet<'a>, LoadError> {
    let t = |s: &str| format!("blk.{i}.{s}");
    let (d, nv, nk) = (b.d, hp.ssm_rank, hp.ssm_group);
    let (kd, vd) = (hp.ssm_state, hp.ssm_state);
    let (key_dim, value_dim) = (nk * kd, nv * vd);
    let channels = 2 * key_dim + value_dim;
    // Qwen4 merges the qkv projection with the output gate, and beta with
    // alpha, into one tensor each; older files keep them apart.
    let (qkv, z) = match l.header().tensor(&t("attn_qkv_gate.weight")) {
        Some(_) => {
            let merged = l.matrix(&t("attn_qkv_gate.weight"), d, channels + value_dim)?;
            (merged.rows(0, channels), merged.rows(channels, value_dim))
        }
        None => (
            l.matrix(&t("attn_qkv.weight"), d, channels)?,
            l.matrix(&t("attn_gate.weight"), d, value_dim)?,
        ),
    };
    let (beta, alpha) = match l.header().tensor(&t("ssm_beta_alpha.weight")) {
        Some(_) => {
            let merged = l.matrix(&t("ssm_beta_alpha.weight"), d, 2 * nv)?;
            (merged.rows(0, nv), merged.rows(nv, nv))
        }
        None => (
            l.matrix(&t("ssm_beta.weight"), d, nv)?,
            l.matrix(&t("ssm_alpha.weight"), d, nv)?,
        ),
    };
    Ok(DeltaNet {
        qkv,
        z,
        beta,
        alpha,
        dt_bias: l.vector(&t("ssm_dt.bias"), nv)?,
        a: l.vector(&t("ssm_a"), nv)?,
        conv: l.vector(&t("ssm_conv1d.weight"), hp.ssm_conv * channels)?,
        conv_taps: hp.ssm_conv,
        norm: l.vector(&t("ssm_norm.weight"), vd)?,
        out: l.matrix(&t("ssm_out.weight"), value_dim, d)?,
        n_k_heads: nk,
        n_v_heads: nv,
        head_k_dim: kd,
        head_v_dim: vd,
        eps: b.eps,
        output_gate: OutputGate::Sigmoid,
        folding: None,
    })
}

/// QSA: the block selection and its mask, re-exported where the tests and
/// the layer stack read them.
#[cfg(test)]
pub(crate) mod qsa {
    pub(crate) use crate::blocks::{select_blocks, Keep as Mask};
}

#[cfg(test)]
mod tests {
    use kinetic_quant::{Matrix, TensorType};

    use super::{is_recurrent, qsa, Hparams};
    use crate::blocks::{Hyper, Indexer, IndexerCache, Rope, RopeLayout};
    use crate::loader::Loader;

    fn bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn matrix(data: &[u8], rows: usize, cols: usize) -> Matrix<'_> {
        Matrix::new(TensorType::F32, data, rows, cols)
    }

    /// Reads only the header of a real file, never the weights: the whole
    /// file is memory-mapped and nothing past the metadata is touched.
    #[test]
    #[ignore = "needs QWEN4_GGUF, a local Qwen4 GGUF file"]
    fn real_header_reads() {
        let path = std::env::var("QWEN4_GGUF").expect("QWEN4_GGUF");
        let file = kinetic_gguf::GgufFile::open(path).expect("open");
        let hp = Hparams::read(&Loader::new(&file)).expect("hparams");
        println!(
            "layers {} (mtp {}), hc {} x low-rank {}, heads {} / kv {} x {}, \
             rope {} @ {}, compress {}, indexer {} x {} top-k {}, \
             ssm rank {} group {} state {} inner {} conv {}, \
             experts {} of {} (ff {}), engram ngram {} heads/gram {} conv {} width {}",
            hp.n_layer,
            hp.n_mtp,
            hp.hc,
            hp.hc_low_rank,
            hp.n_head,
            hp.n_head_kv,
            hp.head_dim,
            hp.rope_dims,
            hp.rope_base,
            hp.compress_ratio,
            hp.indexer_n_head,
            hp.indexer_head_dim,
            hp.indexer_top_k,
            hp.ssm_rank,
            hp.ssm_group,
            hp.ssm_state,
            hp.ssm_inner,
            hp.ssm_conv,
            hp.n_expert_used,
            hp.n_expert,
            hp.n_ff_exp,
            hp.ngram_size,
            hp.heads_per_ngram,
            hp.ple_conv_kernel,
            hp.embd_per_layer,
        );
    }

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
    fn stages_are_three_delta_nets_then_qsa() {
        let pattern: Vec<bool> = (0..8).map(|i| is_recurrent(i, 8, 0, 4)).collect();
        assert_eq!(pattern, [true, true, true, false, true, true, true, false]);
        assert!(!is_recurrent(8, 9, 1, 4), "the prediction block is QSA");
    }

    #[test]
    fn combine_with_zero_inject_is_a_plain_residual() {
        let (hc, d) = (2, 3);
        let norm = vec![1.0; hc * d];
        let down = bytes(&vec![0.0; hc * hc * d]);
        let up = bytes(&vec![0.0; hc * d]);
        let hyper = Hyper {
            norm,
            down_inject: matrix(&down, hc, hc * d),
            up: matrix(&up, hc * d, 1),
            low_rank: 1,
            hc,
            inject: true,
        };
        let mut residual = vec![1.0; hc * d];
        let block = [0.5, -1.0, 2.0];
        hyper.combine(&mut residual, &block, &[0.0; 2]);
        for s in 0..hc {
            for j in 0..d {
                assert_eq!(residual[s * d + j], 1.0 + block[j]);
            }
        }
    }

    #[test]
    fn combine_scatters_by_stream_weight() {
        let (hc, d) = (2, 1);
        let norm = vec![1.0; hc * d];
        let down = bytes(&vec![0.0; hc * hc * d]);
        let up = bytes(&vec![0.0; hc * d]);
        let hyper = Hyper {
            norm,
            down_inject: matrix(&down, hc, hc * d),
            up: matrix(&up, hc * d, 1),
            low_rank: 1,
            hc,
            inject: true,
        };
        let mut residual = [0.0, 0.0];
        // sigmoid(0) = 0.5 -> weight 1; a large inject approaches weight 2
        hyper.combine(&mut residual, &[1.0], &[0.0, 20.0]);
        assert_eq!(residual[0], 1.0);
        assert!((residual[1] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn mix_of_one_stream_with_identity_gamma_is_half_the_stream() {
        // one stream, d = 2: gamma 1, down rows zero, up rows zero
        // -> gate = 0, sigmoid = 0.5, mixed = mean(xn) * 0.5
        let x = [2.0, 4.0];
        let norm = [1.0, 1.0];
        let down = bytes(&[0.0; 4]); // (low_rank + hc) x (hc*d) = 2 x 2
        let up = bytes(&[0.0; 2]); // (hc*d) x low_rank = 2 x 1
        let hyper = Hyper {
            norm: norm.to_vec(),
            down_inject: matrix(&down, 2, 2),
            up: matrix(&up, 2, 1),
            low_rank: 1,
            hc: 1,
            inject: true,
        };
        let m = hyper.mix(&x, 1e-6);
        let rms = ((2.0f32.powi(2) + 4.0f32.powi(2)) / 2.0).sqrt();
        assert!((m.stream[0] - 0.5 * 2.0 / rms).abs() < 1e-5);
        assert!((m.stream[1] - 0.5 * 4.0 / rms).abs() < 1e-5);
        assert_eq!(m.inject, vec![0.0]);
    }

    #[test]
    fn mix_injects_from_the_last_rows() {
        // low_rank 1, hc 1, d 2: the last row of down_inject is the inject row
        let norm = [1.0, 1.0];
        let down = bytes(&[0.0, 0.0, 0.0, 3.0]); // row 0: down, row 1: inject
        let up = bytes(&[0.0, 0.0]);
        let hyper = Hyper {
            norm: norm.to_vec(),
            down_inject: matrix(&down, 2, 2),
            up: matrix(&up, 2, 1),
            low_rank: 1,
            hc: 1,
            inject: true,
        };
        let m = hyper.mix(&[1.0, 0.0], 1e-6);
        // xn = [1, 0] (rms 1), inject = 3.0 * xn[1] / hc = 0
        assert_eq!(m.inject, vec![0.0]);
        let m = hyper.mix(&[0.0, 2.0], 1e-6);
        // rms normalizes the mean square to 1: xn = [0, 2/sqrt(2)], inject = 3 * xn[1]
        assert!((m.inject[0] - 3.0 * 2.0f32.sqrt()).abs() < 1e-5);
    }

    #[test]
    fn stream_mean_averages_the_streams() {
        let x = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(Hyper::stream_mean(&x, 2, 2), vec![2.0, 3.0]);
    }

    #[test]
    fn indexer_pools_complete_blocks_only() {
        let q = bytes(&[1.0, 0.0, 0.0, 1.0]);
        let k = bytes(&[1.0, 0.0, 0.0, 1.0]);
        let indexer = Indexer {
            q: matrix(&q, 2, 2),
            k: matrix(&k, 2, 2),
            q_norm: vec![1.0; 2],
            k_norm: vec![1.0; 2],
            n_head: 1,
            head_dim: 2,
            pool: 2,
            top_k: 2,
            rope: Rope {
                dims: 2,
                base: 10_000.0,
                factors: None,
                layout: RopeLayout::Neox,
                mscale: 1.0,
            },
            eps: 1e-6,
        };
        let mut cache = IndexerCache::default();
        let h = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 0.0];
        let selected = indexer.select(&h, 0, &mut cache);
        // 4 keys, 2 complete blocks; a token scores only the blocks before
        // its own, which is always part of the visible tail
        assert_eq!(cache.key_rows(), 4);
        assert_eq!(cache.pooled_blocks(), 2);
        assert!(selected[0].is_empty() && selected[1].is_empty());
        assert_eq!(selected[2].len(), 1);
        assert_eq!(selected[3].len(), 1);
    }
}
