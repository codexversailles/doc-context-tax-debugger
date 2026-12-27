"""From-scratch byte-level Byte-Pair Encoding (BPE) in pure Python + regex.

Zero external tokenizer libraries (no tiktoken, no Hugging Face tokenizers).
Designed to stay concise (<250 lines) while exposing training, lossless UTF-8
encoding/decoding, and step-by-step merge tracing for debugging document noise.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

import regex as re

# GPT-4-inspired Unicode pre-tokenization pattern using PyPI `regex`.
# Splitting text into chunks before BPE prevents merges from bridging across
# punctuation, contractions, number runs, or whitespace boundaries.
PRETOKENIZE_PATTERN = re.compile(
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)


@dataclass(frozen=True)
class MergeStep:
    """Single greedy merge applied to a chunk during encoding."""

    step_index: int
    merge_rank: int
    pair: tuple[int, int]
    new_id: int
    merged_bytes: bytes
    tokens_after: tuple[int, ...]


@dataclass(frozen=True)
class ChunkTrace:
    """Complete byte-to-subword merge trace for one pre-tokenized chunk."""

    chunk_text: str
    initial_ids: tuple[int, ...]
    steps: tuple[MergeStep, ...]
    final_ids: tuple[int, ...]
    final_pieces: tuple[bytes, ...]


def _merge_sequence(
    ids: tuple[int, ...], pair: tuple[int, int], new_id: int
) -> tuple[int, ...]:
    """Replace all non-overlapping left-to-right occurrences of `pair`."""
    merged: list[int] = []
    i = 0
    n = len(ids)
    left, right = pair
    while i < n:
        # Match adjacent pair and skip both positions once merged.
        if i + 1 < n and ids[i] == left and ids[i + 1] == right:
            merged.append(new_id)
            i += 2
        else:
            merged.append(ids[i])
            i += 1
    return tuple(merged)


class ByteLevelBPE:
    """Pure-Python byte-level BPE tokenizer with full merge tracing."""

    def __init__(
        self,
        merges: list[tuple[int, int]] | None = None,
        pattern: str = PRETOKENIZE_PATTERN.pattern,
    ) -> None:
        self.pattern_str = pattern
        self._regex = re.compile(pattern)
        # Base vocabulary always maps token IDs 0..255 to single raw UTF-8 bytes.
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.merges: list[tuple[int, int]] = []
        # Map (left_id, right_id) -> (rank_index, merged_token_id) for O(1) lookup.
        self.merge_ranks: dict[tuple[int, int], tuple[int, int]] = {}
        if merges:
            for rank, pair in enumerate(merges):
                new_id = 256 + rank
                self.merges.append(pair)
                self.merge_ranks[pair] = (rank, new_id)
                self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def pretokenize(self, text: str) -> list[str]:
        """Split text into regex chunks before converting each chunk to UTF-8 bytes."""
        return self._regex.findall(text) if text else []

    def train(
        self, text: str, vocab_size: int = 1024, min_freq: int = 2
    ) -> ByteLevelBPE:
        """Train BPE merges greedily on UTF-8 byte chunks from `text`."""
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256 for byte-level BPE")

        # Count unique pre-tokenized byte tuples so training scales with unique
        # chunks rather than rescanning duplicate words across the corpus.
        chunk_freqs: Counter[tuple[int, ...]] = Counter(
            tuple(chunk.encode("utf-8")) for chunk in self.pretokenize(text)
        )

        self.vocab = {i: bytes([i]) for i in range(256)}
        self.merges = []
        self.merge_ranks = {}

        num_merges = vocab_size - 256
        for rank in range(num_merges):
            # Tally weighted adjacent pair frequencies across all active chunks.
            pair_counts: Counter[tuple[int, int]] = Counter()
            for seq, freq in chunk_freqs.items():
                if len(seq) < 2:
                    continue
                for idx in range(len(seq) - 1):
                    pair_counts[(seq[idx], seq[idx + 1])] += freq

            if not pair_counts:
                break

            # Deterministic tie-break: highest count, then smallest token IDs.
            best_pair, best_freq = max(
                pair_counts.items(),
                key=lambda item: (item[1], -item[0][0], -item[0][1]),
            )
            if best_freq < min_freq:
                break

            new_id = 256 + rank
            self.merges.append(best_pair)
            self.merge_ranks[best_pair] = (rank, new_id)
            self.vocab[new_id] = (
                self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            )

            # Apply the winning merge only to chunks that contain `best_pair`.
            updated_freqs: Counter[tuple[int, ...]] = Counter()
            left, right = best_pair
            for seq, freq in chunk_freqs.items():
                if left in seq and right in seq:
                    seq = _merge_sequence(seq, best_pair, new_id)
                updated_freqs[seq] += freq
            chunk_freqs = updated_freqs

        return self

    def _encode_chunk_with_trace(self, chunk: str) -> ChunkTrace:
        """Encode one regex chunk by repeatedly applying the lowest-rank merge."""
        initial = tuple(chunk.encode("utf-8"))
        ids = initial
        steps: list[MergeStep] = []

        while len(ids) >= 2:
            # Find the adjacent pair with the earliest (lowest) training rank.
            best_rank = None
            best_pair = None
            best_new_id = None
            for idx in range(len(ids) - 1):
                candidate = (ids[idx], ids[idx + 1])
                rank_info = self.merge_ranks.get(candidate)
                if rank_info is not None:
                    rank, new_id = rank_info
                    if best_rank is None or rank < best_rank:
                        best_rank = rank
                        best_pair = candidate
                        best_new_id = new_id

            if best_pair is None or best_rank is None or best_new_id is None:
                break

            ids = _merge_sequence(ids, best_pair, best_new_id)
            steps.append(
                MergeStep(
                    step_index=len(steps) + 1,
                    merge_rank=best_rank,
                    pair=best_pair,
                    new_id=best_new_id,
                    merged_bytes=self.vocab[best_new_id],
                    tokens_after=ids,
                )
            )

        pieces = tuple(self.vocab[tid] for tid in ids)
        return ChunkTrace(
            chunk_text=chunk,
            initial_ids=initial,
            steps=tuple(steps),
            final_ids=ids,
            final_pieces=pieces,
        )

    def encode(self, text: str) -> list[int]:
        """Encode any UTF-8 string into integer token IDs."""
        token_ids: list[int] = []
        for chunk in self.pretokenize(text):
            token_ids.extend(self._encode_chunk_with_trace(chunk).final_ids)
        return token_ids

    def decode(self, token_ids: list[int] | tuple[int, ...]) -> str:
        """Decode token IDs back into a UTF-8 string (lossless on valid UTF-8)."""
        raw = b"".join(self.vocab[tid] for tid in token_ids)
        return raw.decode("utf-8", errors="replace")

    def trace_merges(self, text: str) -> list[ChunkTrace]:
        """Return step-by-step merge traces for every pre-tokenized chunk."""
        return [
            self._encode_chunk_with_trace(chunk)
            for chunk in self.pretokenize(text)
        ]

    def token_bytes(self, token_id: int) -> bytes:
        """Inspect raw UTF-8 bytes represented by a single token ID."""
        return self.vocab[token_id]

    def save(self, path: Path | str) -> Path:
        """Persist learned merge rules and regex pattern as JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "1.0.0",
            "pattern": self.pattern_str,
            "vocab_size": self.vocab_size,
            "merges": [[a, b] for a, b in self.merges],
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | str) -> ByteLevelBPE:
        """Reconstruct a trained ByteLevelBPE instance from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        merges = [(int(a), int(b)) for a, b in data["merges"]]
        return cls(merges=merges, pattern=str(data["pattern"]))
