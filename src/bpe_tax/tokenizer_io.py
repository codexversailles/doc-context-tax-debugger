from __future__ import annotations

import array
from collections import Counter, defaultdict
import heapq
import json
from pathlib import Path
from typing import Any

from bpe_tax.bpe import PRETOKENIZE_PATTERN, ByteLevelBPE, _merge_sequence

DEFAULT_CONTRACTS_DIR = Path(__file__).resolve().parents[2] / "contracts"

SPECIAL_TOKEN_NAMES: tuple[str, ...] = (
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|sep|>",
    "<|doc|>",
    "<|query|>",
    "<|json|>",
    "<|unk|>",
)


def build_special_tokens(total_vocab_size: int = 4096) -> dict[str, int]:
    if total_vocab_size < 256 + len(SPECIAL_TOKEN_NAMES):
        raise ValueError(
            f"total_vocab_size must be at least {256 + len(SPECIAL_TOKEN_NAMES)}"
        )
    start_id = total_vocab_size - len(SPECIAL_TOKEN_NAMES)
    return {name: start_id + idx for idx, name in enumerate(SPECIAL_TOKEN_NAMES)}


def train_bpe_indexed(
    text: str,
    *,
    num_merges: int,
    min_freq: int = 2,
    pattern: str = PRETOKENIZE_PATTERN.pattern,
) -> ByteLevelBPE:
    base = ByteLevelBPE(pattern=pattern)
    raw_freqs: Counter[tuple[int, ...]] = Counter(
        tuple(chunk.encode("utf-8")) for chunk in base.pretokenize(text)
    )
    seqs: list[tuple[int, ...]] = []
    freqs: list[int] = []
    pair_counts: dict[tuple[int, int], int] = defaultdict(int)
    pair_to_seqs: dict[tuple[int, int], set[int]] = defaultdict(set)

    for seq, freq in raw_freqs.items():
        if len(seq) < 2:
            continue
        sid = len(seqs)
        seqs.append(seq)
        freqs.append(freq)
        for idx in range(len(seq) - 1):
            pair = (seq[idx], seq[idx + 1])
            pair_counts[pair] += freq
            pair_to_seqs[pair].add(sid)

    heap: list[tuple[int, int, int]] = [
        (-count, pair[0], pair[1])
        for pair, count in pair_counts.items()
        if count >= min_freq
    ]
    heapq.heapify(heap)

    merges: list[tuple[int, int]] = []
    for rank in range(num_merges):
        best_pair: tuple[int, int] | None = None
        while heap:
            neg_count, left, right = heapq.heappop(heap)
            cand = (left, right)
            cur = pair_counts.get(cand, 0)
            if cur < min_freq:
                continue
            if cur == -neg_count:
                best_pair = cand
                break
            heapq.heappush(heap, (-cur, left, right))

        if best_pair is None:
            break

        new_id = 256 + rank
        merges.append(best_pair)
        affected_ids = list(pair_to_seqs.pop(best_pair, ()))
        pair_counts[best_pair] = 0
        touched_pairs: set[tuple[int, int]] = set()

        for sid in affected_ids:
            old_seq = seqs[sid]
            new_seq = _merge_sequence(old_seq, best_pair, new_id)
            if new_seq == old_seq:
                continue
            freq = freqs[sid]
            for idx in range(len(old_seq) - 1):
                p = (old_seq[idx], old_seq[idx + 1])
                if p != best_pair:
                    pair_counts[p] -= freq
                    touched_pairs.add(p)
            seqs[sid] = new_seq
            for idx in range(len(new_seq) - 1):
                p = (new_seq[idx], new_seq[idx + 1])
                pair_counts[p] += freq
                pair_to_seqs[p].add(sid)
                touched_pairs.add(p)

        for p in touched_pairs:
            cnt = pair_counts.get(p, 0)
            if cnt >= min_freq:
                heapq.heappush(heap, (-cnt, p[0], p[1]))

    return ByteLevelBPE(merges=merges, pattern=pattern)


def _display_token_bytes(raw: bytes) -> str:
    try:
        decoded = raw.decode("utf-8")
        if decoded.isprintable():
            return decoded
    except UnicodeDecodeError:
        pass
    return "".join(
        chr(b) if 32 <= b <= 126 else f"\\x{b:02x}" for b in raw
    )


class SharedTokenizer:
    def __init__(
        self,
        bpe: ByteLevelBPE,
        special_tokens: dict[str, int] | None = None,
    ) -> None:
        self.bpe = bpe
        self.special_tokens: dict[str, int] = dict(
            special_tokens if special_tokens is not None else build_special_tokens(bpe.vocab_size + len(SPECIAL_TOKEN_NAMES))
        )
        self.id_to_special: dict[int, str] = {
            tid: name for name, tid in self.special_tokens.items()
        }
        overlap = set(self.bpe.vocab.keys()) & set(self.id_to_special.keys())
        if overlap:
            raise ValueError(f"Special token IDs collide with BPE vocab IDs: {sorted(overlap)[:5]}")
        self._max_id = max(
            max(self.bpe.vocab.keys()),
            max(self.id_to_special.keys(), default=0),
        )
        if self._max_id > 65535:
            raise ValueError("SharedTokenizer requires uint16-compatible IDs (<= 65535)")

    @property
    def vocab_size(self) -> int:
        return self._max_id + 1

    @property
    def pad_id(self) -> int:
        return self.special_tokens["<|pad|>"]

    @property
    def bos_id(self) -> int:
        return self.special_tokens["<|bos|>"]

    @property
    def eos_id(self) -> int:
        return self.special_tokens["<|eos|>"]

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)
        ids.extend(self.bpe.encode(text))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(
        self,
        token_ids: list[int] | tuple[int, ...],
        *,
        skip_special_tokens: bool = True,
    ) -> str:
        if skip_special_tokens:
            clean = [tid for tid in token_ids if tid not in self.id_to_special]
            return self.bpe.decode(clean)
        parts: list[str] = []
        buf: list[int] = []
        for tid in token_ids:
            if tid in self.id_to_special:
                if buf:
                    parts.append(self.bpe.decode(buf))
                    buf.clear()
                parts.append(self.id_to_special[tid])
            else:
                buf.append(tid)
        if buf:
            parts.append(self.bpe.decode(buf))
        return "".join(parts)

    def encode_uint16(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> bytes:
        arr = array.array("H", self.encode(text, add_bos=add_bos, add_eos=add_eos))
        if arr.itemsize != 2:
            raise RuntimeError("Unexpected uint16 array itemsize")
        if array.array("H", [1]).tobytes() != b"\x01\x00":
            arr.byteswap()
        return arr.tobytes()

    def decode_uint16(
        self,
        raw_bytes: bytes,
        *,
        skip_special_tokens: bool = True,
    ) -> str:
        if len(raw_bytes) % 2 != 0:
            raise ValueError("uint16 token buffer length must be even")
        arr = array.array("H")
        arr.frombytes(raw_bytes)
        if array.array("H", [1]).tobytes() != b"\x01\x00":
            arr.byteswap()
        return self.decode(list(arr), skip_special_tokens=skip_special_tokens)

    def export_contract(
        self,
        contracts_dir: Path | str = DEFAULT_CONTRACTS_DIR,
    ) -> tuple[Path, Path]:
        target_dir = Path(contracts_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        vocab_path = target_dir / "vocab.json"
        merges_path = target_dir / "merges.txt"

        tokens_entries: list[dict[str, Any]] = []
        for tid in sorted(self.bpe.vocab.keys()):
            raw = self.bpe.vocab[tid]
            tokens_entries.append(
                {
                    "id": tid,
                    "hex": raw.hex(),
                    "text": _display_token_bytes(raw),
                }
            )

        vocab_payload = {
            "version": "2.0.0",
            "format": "byte-level-bpe-uint16",
            "vocab_size": self.vocab_size,
            "base_byte_count": 256,
            "merge_count": len(self.bpe.merges),
            "id_dtype": "uint16",
            "pretokenize_pattern": self.bpe.pattern_str,
            "special_tokens": self.special_tokens,
            "tokens": tokens_entries,
        }
        vocab_path.write_text(
            json.dumps(vocab_payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )

        merge_lines = [
            f"#version: 2.0.0 | format: byte-level-bpe | vocab_size: {self.vocab_size} | merges: {len(self.bpe.merges)}",
            "#columns: left_id right_id new_id",
        ]
        for rank, (left, right) in enumerate(self.bpe.merges):
            merge_lines.append(f"{left} {right} {256 + rank}")
        merges_path.write_text("\n".join(merge_lines) + "\n", encoding="utf-8")
        return vocab_path, merges_path

    @classmethod
    def from_contract(
        cls,
        contracts_dir: Path | str = DEFAULT_CONTRACTS_DIR,
    ) -> SharedTokenizer:
        base_dir = Path(contracts_dir)
        vocab_data = json.loads((base_dir / "vocab.json").read_text(encoding="utf-8"))
        merges: list[tuple[int, int]] = []
        for line in (base_dir / "merges.txt").read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            left, right, new_id = int(parts[0]), int(parts[1]), int(parts[2])
            expected_id = 256 + len(merges)
            if new_id != expected_id:
                raise ValueError(f"Non-contiguous merge ID {new_id}, expected {expected_id}")
            merges.append((left, right))

        bpe = ByteLevelBPE(
            merges=merges,
            pattern=str(vocab_data["pretokenize_pattern"]),
        )
        for entry in vocab_data["tokens"]:
            tid = int(entry["id"])
            expected_bytes = bytes.fromhex(entry["hex"])
            if bpe.vocab.get(tid) != expected_bytes:
                raise ValueError(f"Vocab mismatch at token ID {tid}")

        specials = {str(k): int(v) for k, v in vocab_data["special_tokens"].items()}
        return cls(bpe=bpe, special_tokens=specials)
