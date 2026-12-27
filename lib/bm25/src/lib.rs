//! Standalone BM25 sparse-vector embedding.
//!
//! Compute-only crate: no qdrant types, no tokenizer pipeline. Tokenize text
//! with whatever pipeline you have, then pass the tokens to [`Bm25::embed_query`]
//! / [`Bm25::embed_document`] to get a [`SparseEmbedding`].

use std::borrow::Cow;
use std::fmt;

use murmur3_32::Murmur3;

/// Stack buffer capacity for query token IDs before spilling to the heap.
const STACK_QUERY_IDS: usize = 64;

/// Stack buffer capacity for document token IDs before spilling to the heap,
/// matching [`Bm25Params::DEFAULT_AVG_DOC_LEN`].
const STACK_DOC_IDS: usize = 256;

#[cfg(feature = "basic-tokenizer")]
pub mod basic_tokenizer;

/// BM25 hyperparameters.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Bm25Params {
    /// Term-frequency saturation. Higher means TF has more impact. Conventionally 1.2.
    pub k1: f64,
    /// Length normalization. 0 = none, 1 = full. Conventionally 0.75.
    pub b: f64,
    /// Expected average document length (in tokens) for the corpus.
    pub avg_doc_len: f64,
}

impl Bm25Params {
    pub const DEFAULT_K1: f64 = 1.2;
    pub const DEFAULT_B: f64 = 0.75;
    pub const DEFAULT_AVG_DOC_LEN: f64 = 256.0;

    /// Reject parameters that would produce `NaN` or nonsensical weights:
    /// `k1` must be finite and non-negative, `b` must be in `[0.0, 1.0]`,
    /// and `avg_doc_len` must be finite and strictly positive (it is a divisor).
    pub fn validate(&self) -> Result<(), Bm25Error> {
        if !self.k1.is_finite() || self.k1 < 0.0 {
            return Err(Bm25Error::InvalidK1(self.k1));
        }
        if !self.b.is_finite() || !(0.0..=1.0).contains(&self.b) {
            return Err(Bm25Error::InvalidB(self.b));
        }
        if !self.avg_doc_len.is_finite() || self.avg_doc_len <= 0.0 {
            return Err(Bm25Error::InvalidAvgDocLen(self.avg_doc_len));
        }
        Ok(())
    }
}

impl Default for Bm25Params {
    fn default() -> Self {
        Self {
            k1: Self::DEFAULT_K1,
            b: Self::DEFAULT_B,
            avg_doc_len: Self::DEFAULT_AVG_DOC_LEN,
        }
    }
}

/// Error returned by [`Bm25Params::validate`] / [`Bm25::new`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Bm25Error {
    /// `k1` was negative, NaN, or infinite.
    InvalidK1(f64),
    /// `b` was outside `[0.0, 1.0]`, NaN, or infinite.
    InvalidB(f64),
    /// `avg_doc_len` was non-positive, NaN, or infinite.
    InvalidAvgDocLen(f64),
}

impl fmt::Display for Bm25Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidK1(v) => write!(f, "BM25 k1 must be finite and >= 0, got {v}"),
            Self::InvalidB(v) => write!(f, "BM25 b must be finite and in [0.0, 1.0], got {v}"),
            Self::InvalidAvgDocLen(v) => {
                write!(f, "BM25 avg_doc_len must be finite and > 0, got {v}")
            }
        }
    }
}

impl std::error::Error for Bm25Error {}

/// Sparse output of an embedding step. Indices are token hashes (see [`token_id`]),
/// values are TF-weights for documents or `1.0` for queries.
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SparseEmbedding {
    pub indices: Vec<u32>,
    pub values: Vec<f32>,
}

impl SparseEmbedding {
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }
}

/// BM25 embedder. Pure compute over pre-tokenized input.
#[derive(Debug, Clone, Copy)]
pub struct Bm25 {
    params: Bm25Params,
}

impl Bm25 {
    pub fn new(params: Bm25Params) -> Result<Self, Bm25Error> {
        params.validate()?;
        Ok(Self { params })
    }

    /// Embed a search query: each unique token gets weight `1.0`. Indices are
    /// returned sorted (post-dedup invariant).
    pub fn embed_query(&self, tokens: &[Cow<'_, str>]) -> SparseEmbedding {
        if tokens.is_empty() {
            return SparseEmbedding::empty();
        }

        if tokens.len() <= STACK_QUERY_IDS {
            let mut ids = [0u32; STACK_QUERY_IDS];
            for (slot, token) in ids.iter_mut().zip(tokens) {
                *slot = token_id(token);
            }
            return self.embed_query_ids(&mut ids[..tokens.len()]);
        }

        let mut ids: Vec<u32> = tokens.iter().map(|t| token_id(t)).collect();
        self.embed_query_ids(&mut ids)
    }

    /// Embed pre-hashed query token IDs (as produced by [`token_id`]): each unique
    /// ID gets weight `1.0` and indices are returned sorted.
    ///
    /// Sorts `token_ids` in place so callers can stream tokens from a tokenizer
    /// without buffering intermediate token strings.
    pub fn embed_query_ids(&self, token_ids: &mut [u32]) -> SparseEmbedding {
        if token_ids.is_empty() {
            return SparseEmbedding::empty();
        }

        token_ids.sort_unstable();
        let unique = count_unique_sorted(token_ids);
        if unique == token_ids.len() {
            return SparseEmbedding {
                indices: token_ids.to_vec(),
                values: vec![1.0; unique],
            };
        }

        let mut indices = Vec::with_capacity(unique);
        let mut prev = token_ids[0];
        indices.push(prev);
        for &id in &token_ids[1..] {
            if id != prev {
                indices.push(id);
                prev = id;
            }
        }
        let values = vec![1.0; indices.len()];
        SparseEmbedding { indices, values }
    }

    /// Embed a document: each unique token gets the BM25 term-frequency weight.
    pub fn embed_document(&self, tokens: &[Cow<'_, str>]) -> SparseEmbedding {
        if tokens.is_empty() {
            return SparseEmbedding::empty();
        }

        if tokens.len() <= STACK_DOC_IDS {
            let mut ids = [0u32; STACK_DOC_IDS];
            for (slot, token) in ids.iter_mut().zip(tokens) {
                *slot = token_id(token);
            }
            return self.embed_document_ids(&mut ids[..tokens.len()]);
        }

        let mut ids: Vec<u32> = tokens.iter().map(|t| token_id(t)).collect();
        self.embed_document_ids(&mut ids)
    }

    /// Embed pre-hashed document token IDs (as produced by [`token_id`]): each
    /// unique ID gets the BM25 term-frequency weight with `token_ids.len()` as
    /// the document length, and indices are returned sorted.
    ///
    /// Sorts `token_ids` in place so callers can stream tokens from a tokenizer
    /// without buffering intermediate token strings.
    pub fn embed_document_ids(&self, token_ids: &mut [u32]) -> SparseEmbedding {
        if token_ids.is_empty() {
            return SparseEmbedding::empty();
        }

        let doc_len = token_ids.len() as f64;
        token_ids.sort_unstable();
        let unique = count_unique_sorted(token_ids);

        let Bm25Params { k1, b, avg_doc_len } = self.params;
        let k1_plus_1 = k1 + 1.0;
        let len_norm = 1.0 - b + b * doc_len / avg_doc_len;
        let tf_one = (k1_plus_1 / k1.mul_add(len_norm, 1.0)) as f32;
        if unique == token_ids.len() {
            return SparseEmbedding {
                indices: token_ids.to_vec(),
                values: vec![tf_one; unique],
            };
        }

        let mut indices = Vec::with_capacity(unique);
        let mut values = Vec::with_capacity(unique);

        let mut i = 0;
        while i < token_ids.len() {
            let id = token_ids[i];
            let start = i;
            i += 1;
            while i < token_ids.len() && token_ids[i] == id {
                i += 1;
            }
            let count = i - start;
            let tf = if count == 1 {
                tf_one
            } else {
                let n = count as f64;
                ((n * k1_plus_1) / k1.mul_add(len_norm, n)) as f32
            };
            indices.push(id);
            values.push(tf);
        }

        SparseEmbedding { indices, values }
    }
}

#[inline]
fn count_unique_sorted(sorted: &[u32]) -> usize {
    debug_assert!(!sorted.is_empty());
    let mut unique = 1;
    for pair in sorted.windows(2) {
        unique += usize::from(pair[0] != pair[1]);
    }
    unique
}

/// Stable token → `u32` mapping used by [`Bm25`]. Wire-compatible with qdrant's
/// existing BM25 sparse vectors: murmur3 32-bit, then `|i32|` to make it positive.
pub fn token_id(token: &str) -> u32 {
    (Murmur3::hash(0, token.as_bytes()) as i32).unsigned_abs()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ws(input: &str) -> Vec<Cow<'_, str>> {
        input.split_whitespace().map(Cow::Borrowed).collect()
    }

    #[test]
    fn params_defaults() {
        let p = Bm25Params::default();
        assert_eq!(p.k1, 1.2);
        assert_eq!(p.b, 0.75);
        assert_eq!(p.avg_doc_len, 256.0);
    }

    #[test]
    fn empty_input_yields_empty_embedding() {
        let bm = Bm25::new(Bm25Params::default()).unwrap();
        assert!(bm.embed_query(&ws("")).is_empty());
        assert!(bm.embed_document(&ws("   ")).is_empty());
    }

    #[test]
    fn query_dedupes_and_uses_unit_weights() {
        let bm = Bm25::new(Bm25Params::default()).unwrap();
        let e = bm.embed_query(&ws("foo bar foo baz bar"));
        assert_eq!(e.indices.len(), 3);
        assert!(e.values.iter().all(|&v| v == 1.0));
        // Indices must be sorted (post-dedup invariant).
        assert!(e.indices.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn document_tf_formula_matches_reference() {
        // Reference: doc has 5 tokens, "the" appears 2x; k1=1.2, b=0.75, avg_len=5.
        // tf = n * (k1 + 1) / (k1 * (1 - b + b * doc_len / avg_len) + n)
        //    = 2 * 2.2 / (1.2 * (0.25 + 0.75 * 1) + 2)
        //    = 4.4 / (1.2 * 1.0 + 2) = 4.4 / 3.2 = 1.375
        let params = Bm25Params {
            k1: 1.2,
            b: 0.75,
            avg_doc_len: 5.0,
        };
        let bm = Bm25::new(params).unwrap();
        let e = bm.embed_document(&ws("the cat sat on the"));
        let id_the = token_id("the");
        let v = e
            .indices
            .iter()
            .zip(&e.values)
            .find(|(i, _)| **i == id_the)
            .map(|(_, v)| *v)
            .expect("token 'the' should appear");
        assert!((v - 1.375).abs() < 1e-5, "got {v}");
    }

    #[test]
    fn document_lengths_affect_tf() {
        // Longer doc, same token count → length normalization kicks in.
        let params = Bm25Params {
            k1: 1.2,
            b: 0.75,
            avg_doc_len: 5.0,
        };
        let bm = Bm25::new(params).unwrap();
        let short = bm.embed_document(&ws("foo bar foo"));
        let long = bm.embed_document(&ws(
            "foo bar foo lorem ipsum dolor sit amet consectetur adipiscing",
        ));
        let foo = token_id("foo");
        let v_short = short
            .indices
            .iter()
            .zip(&short.values)
            .find(|(i, _)| **i == foo)
            .map(|(_, v)| *v)
            .unwrap();
        let v_long = long
            .indices
            .iter()
            .zip(&long.values)
            .find(|(i, _)| **i == foo)
            .map(|(_, v)| *v)
            .unwrap();
        assert!(
            v_long < v_short,
            "longer doc should down-weight repeated terms ({v_short} vs {v_long})"
        );
    }

    #[test]
    fn token_id_is_deterministic() {
        // Lock the wire format. Changing this is a breaking change for any
        // sparse vector store that already indexed BM25 output.
        assert_eq!(token_id(""), token_id(""));
        assert_eq!(token_id("hello"), token_id("hello"));
        assert_ne!(token_id("hello"), token_id("Hello"));
    }

    #[test]
    fn invalid_params_are_rejected() {
        let cases = [
            Bm25Params {
                k1: -1.0,
                ..Default::default()
            },
            Bm25Params {
                b: 1.5,
                ..Default::default()
            },
            Bm25Params {
                avg_doc_len: 0.0,
                ..Default::default()
            },
            Bm25Params {
                avg_doc_len: f64::NAN,
                ..Default::default()
            },
        ];
        for params in cases {
            assert!(
                Bm25::new(params).is_err(),
                "expected validation failure for {params:?}",
            );
        }
    }

    #[test]
    fn stack_and_heap_paths_match_ids_and_formula() {
        let params = Bm25Params {
            k1: 1.5,
            b: 0.6,
            avg_doc_len: 128.0,
        };
        let bm = Bm25::new(params).unwrap();

        for len in [1, 63, 64, 65, 255, 256, 257, 400] {
            let unique_owned: Vec<String> = (0..len).map(|i| format!("u{i}")).collect();
            let unique: Vec<Cow<'_, str>> = unique_owned
                .iter()
                .map(|s| Cow::Borrowed(s.as_str()))
                .collect();
            let dup_owned: Vec<String> = (0..len).map(|i| format!("t{}", i % 17)).collect();
            let dup: Vec<Cow<'_, str>> = dup_owned
                .iter()
                .map(|s| Cow::Borrowed(s.as_str()))
                .collect();

            for tokens in [&unique, &dup] {
                let mut q_ids: Vec<u32> = tokens.iter().map(|t| token_id(t)).collect();
                assert_eq!(bm.embed_query(tokens), bm.embed_query_ids(&mut q_ids));

                let mut d_ids: Vec<u32> = tokens.iter().map(|t| token_id(t)).collect();
                let emb = bm.embed_document(tokens);
                assert_eq!(emb, bm.embed_document_ids(&mut d_ids));
                assert!(emb.indices.windows(2).all(|w| w[0] < w[1]));
                assert_eq!(emb.indices.len(), emb.values.len());
            }
        }
    }
}
