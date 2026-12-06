//! What exact copies of a sequence need from each mixer: its state as plain
//! buffers in a fixed order, and cutting attention caches back in place.

use std::borrow::Cow;

use super::{KvStore, Mixer, MixerState};

/// A state buffer to fill in place: a plain vector, or a cache store that
/// re-quantizes what is written to it.
pub enum BufferMut<'a> {
    F32(&'a mut Vec<f32>),
    Store(&'a mut KvStore),
}

impl BufferMut<'_> {
    /// Replaces the buffer with `values`.
    pub fn set(&mut self, values: Vec<f32>) {
        match self {
            BufferMut::F32(v) => **v = values,
            BufferMut::Store(s) => s.assign(&values),
        }
    }
}

impl MixerState {
    /// The buffers that make up the state, in a fixed order. An open
    /// checkpoint is not part of it.
    pub fn buffers(&self) -> Vec<Cow<'_, [f32]>> {
        match self {
            MixerState::Attention(c) => vec![c.k.values(), c.v.values()],
            MixerState::DeltaNet(s) => vec![Cow::Borrowed(&s.s), Cow::Borrowed(&s.conv.past)],
            MixerState::ShortConv(s) => vec![Cow::Borrowed(&s.window.past)],
            MixerState::Mamba2(s) => vec![Cow::Borrowed(&s.s), Cow::Borrowed(&s.conv.past)],
            MixerState::Parallel(s) => s.iter().flat_map(MixerState::buffers).collect(),
            MixerState::Relative(s) => [s.kv.k.values(), s.kv.v.values()]
                .into_iter()
                .chain(s.convs.iter().map(|c| Cow::Borrowed(&c.past[..])))
                .collect(),
            MixerState::Qsa(s) => s.buffers(),
        }
    }

    /// The buffers of [`MixerState::buffers`], to fill in place.
    pub fn buffers_mut(&mut self) -> Vec<BufferMut<'_>> {
        match self {
            MixerState::Attention(c) => {
                vec![BufferMut::Store(&mut c.k), BufferMut::Store(&mut c.v)]
            }
            MixerState::DeltaNet(s) => {
                vec![BufferMut::F32(&mut s.s), BufferMut::F32(&mut s.conv.past)]
            }
            MixerState::ShortConv(s) => vec![BufferMut::F32(&mut s.window.past)],
            MixerState::Mamba2(s) => {
                vec![BufferMut::F32(&mut s.s), BufferMut::F32(&mut s.conv.past)]
            }
            MixerState::Parallel(s) => s.iter_mut().flat_map(MixerState::buffers_mut).collect(),
            MixerState::Relative(s) => {
                [BufferMut::Store(&mut s.kv.k), BufferMut::Store(&mut s.kv.v)]
                    .into_iter()
                    .chain(s.convs.iter_mut().map(|c| BufferMut::F32(&mut c.past)))
                    .collect()
            }
            MixerState::Qsa(s) => s.buffers_mut(),
        }
    }
}

impl Mixer<'_> {
    /// The length of each buffer of a state after `pos` tokens, in the order
    /// of [`MixerState::buffers`].
    pub fn buffer_lens(&self, pos: usize) -> Vec<usize> {
        match self {
            Mixer::Attention(a) => {
                let rows = a.window.map_or(pos, |w| pos.min(w));
                vec![rows * a.n_head_kv * a.head_dim; 2]
            }
            Mixer::DeltaNet(d) => vec![
                d.n_v_heads * d.head_v_dim * d.head_k_dim,
                d.qkv.rows * (d.conv_taps - 1),
            ],
            Mixer::ShortConv(s) => vec![s.out_proj.cols * (s.taps - 1)],
            Mixer::Mamba2(m) => vec![
                m.n_head * m.head_dim * m.d_state,
                m.conv_bias.len() * (m.conv_taps - 1),
            ],
            Mixer::Parallel(ms) => ms.iter().flat_map(|m| m.buffer_lens(pos)).collect(),
            Mixer::Relative(a) => a.buffer_lens(pos),
            Mixer::Qsa(q) => q.buffer_lens(pos),
        }
    }

    /// Whether a mark has to copy this mixer's state for a later truncation
    /// to return to it; a cache of every position can always be cut instead.
    pub fn needs_mark(&self) -> bool {
        match self {
            Mixer::Attention(a) => a.window.is_some(),
            Mixer::Qsa(q) => q.attention.window.is_some(),
            Mixer::Parallel(ms) => ms.iter().any(Mixer::needs_mark),
            _ => true,
        }
    }

    /// Whether a state after `pos` tokens can be cut back to any shorter
    /// length in place: attention caches can, until a window ring starts
    /// overwriting old positions; recurrent states never can.
    pub fn truncates_in_place(&self, pos: usize) -> bool {
        match self {
            Mixer::Attention(a) => a.window.is_none_or(|w| pos <= w),
            Mixer::Qsa(q) => q.attention.window.is_none_or(|w| pos <= w),
            Mixer::Parallel(ms) => ms.iter().all(|m| m.truncates_in_place(pos)),
            Mixer::DeltaNet(_) | Mixer::ShortConv(_) | Mixer::Mamba2(_) | Mixer::Relative(_) => {
                false
            }
        }
    }

    /// Keeps the first `len` positions of an attention cache that
    /// [`Mixer::truncates_in_place`].
    pub fn truncate(&self, state: &mut MixerState, len: usize) {
        match (self, state) {
            (Mixer::Attention(a), MixerState::Attention(c)) => {
                let n = len * a.n_head_kv * a.head_dim;
                c.k.truncate(n);
                c.v.truncate(n);
            }
            (Mixer::Qsa(q), MixerState::Qsa(s)) => q.truncate(s, len),
            (Mixer::Parallel(ms), MixerState::Parallel(ss)) => {
                ms.iter().zip(ss).for_each(|(m, s)| m.truncate(s, len))
            }
            _ => unreachable!("only attention caches truncate in place"),
        }
    }
}
