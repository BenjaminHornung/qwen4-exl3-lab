#!/usr/bin/env python3
"""
NariQ-Inspired Mixed Calibration Builder for Qwen4-35B-A3B EXL3-v5.

Builds ONE packed safetensors calibration file combining:

  * ``--fsbon-ratio`` (default 55%) selected Tier-1 FS-BoN traces, formatted in
    Qwen4's exact chat template (system + user +  thinking...</think> + assistant
    + tool JSON when present), packed turn-after-turn / trace-after-trace into
    rows up to ``--cal-cols`` (4096 by default, crossing Qwen4's
    ``QSA_SPARSE_THRESHOLD=2051`` so the sparse-attention path is calibrated too).
  * the remaining rows from ExLlamaV3's bundled ``standard_cal_data/*.utf8``
    mix (wiki / c4 / code / multilingual / technical / tiny), preserving the
    stock relative weights, plus a small ``--random-vocab-frac`` (~5%) slice of
    uniform random vocabulary rows for ``lm_head`` and rare-expert Hessian
    coverage (German / multilingual experts never starve).

The output is exactly what ``convert_model.py -cd <file> -cc 4096 -cr 128``
expects (``get_file_calibration``): ``input_ids`` int64 ``[rows, cols]``
right-padded, and ``lengths`` int64 ``[rows]`` with each row's real length.

Examples
--------
Real build (needs the HF tokenizer)::

    python exl3_v5/build_nariq_cal.py \
        --model-dir /path/to/Swift-Qwen4-35B-A3B-Uncensored-Heretic \
        --fsbon-jsonl training/tier1_fsbon_dataset.jsonl \
        --cal-rows 128 --cal-cols 4096 \
        --out nariq_cal_qwen4.safetensors

Dry run (no tokenizer needed, validates inputs and prints the mix)::

    python exl3_v5/build_nariq_cal.py --dry-run

CPU self-test with the built-in byte tokenizer and synthetic stock text::

    python exl3_v5/build_nariq_cal.py --tokenizer-impl char \
        --stock-dir /tmp/fake_stock --out /tmp/test_cal.safetensors
"""
from __future__ import annotations

import argparse
import json
import os
import random

import torch

QSA_SPARSE_THRESHOLD = 2051  # Qwen4: rows above this use the sparse QSA path

# ExLlamaV3's bundled-corpus relative weights (calibration_data.get_default_calibration)
STOCK_WEIGHTS = {
    "wiki": 50,
    "c4": 20,
    "code": 20,
    "multilingual": 10,
    "technical": 10,
    "tiny": 5,
}
STOCK_FILES = {
    "wiki": "wiki.utf8",
    "c4": "c4.utf8",
    "code": "code.utf8",
    "multilingual": "multilingual.utf8",
    "technical": "technical.utf8",
    "tiny": "tiny.utf8",
}

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# Stock corpus discovery
# ---------------------------------------------------------------------------
def find_stock_dir(explicit: str | None) -> str | None:
    candidates = []
    if explicit:
        candidates.append(explicit)
    if os.environ.get("NARIQ_STOCK_DIR"):
        candidates.append(os.environ["NARIQ_STOCK_DIR"])
    if os.environ.get("EXLLAMAV3_CAL_DATA"):
        candidates.append(os.environ["EXLLAMAV3_CAL_DATA"])
    for base in (os.getcwd(), REPO_ROOT):
        candidates.append(os.path.join(base, "standard_cal_data"))
    try:
        import exllamav3
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(exllamav3.__file__)), "conversion", "standard_cal_data"))
    except Exception:
        pass
    for c in candidates:
        if c and os.path.isdir(c) and any(os.path.exists(os.path.join(c, f)) for f in STOCK_FILES.values()):
            return os.path.abspath(c)
    return None


# ---------------------------------------------------------------------------
# Tokenizer adapters
# ---------------------------------------------------------------------------
class CharTokenizer:
    """Byte-level stand-in used for CPU tests (no model download)."""

    vocab_size = 256
    random_vocab_hi = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def apply_chat_template(self, messages, tools=None) -> list[int]:
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m.get('content') or ''}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        return self.encode("".join(parts))


class Exl3Tokenizer:
    """Native ExLlamaV3 tokenizer (exact match to convert_model.py, zero transformers dep)."""
    def __init__(self, model_dir: str):
        from exllamav3 import Config, Tokenizer
        cfg = Config.from_directory(model_dir)
        self.tok = Tokenizer.from_config(cfg)
        self.vocab_size = int(self.tok.actual_vocab_size)
        self.random_vocab_hi = self.vocab_size

    def encode(self, text: str) -> list[int]:
        ids = self.tok.encode(text, encode_special_tokens=True, add_bos=False, add_eos=False)
        return ids[0].tolist() if hasattr(ids, "tolist") else list(ids)

    def apply_chat_template(self, messages, tools=None) -> list[int]:
        parts = []
        if tools:
            import json as _json
            tool_block = "\n".join(_json.dumps(t, ensure_ascii=False) for t in tools)
            parts.append(f"<|im_start|>system\n# Tools\n{tool_block}<|im_end|>\n")
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m.get('content') or ''}<|im_end|>\n")
        return self.encode("".join(parts))


class HFTokenizer:
    def __init__(self, model_dir: str):
        from transformers import AutoTokenizer
        try:
            self.tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
        except Exception:
            self.tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        self.vocab_size = len(self.tok)
        # Never sample ids the model's embedding does not cover (added tokens can
        # push len(tokenizer) past the embedding rows).
        self.random_vocab_hi = int(min(len(self.tok), getattr(self.tok, "vocab_size", len(self.tok))))

    def encode(self, text: str) -> list[int]:
        return list(self.tok.encode(text, add_special_tokens=False))

    def apply_chat_template(self, messages, tools=None) -> list[int]:
        kwargs = {"tokenize": True, "add_generation_prompt": False, "return_dict": False}
        if tools:
            kwargs["tools"] = tools
        last_err = None
        # Qwen4 templates take enable_thinking (and occasionally other flags); try the
        # thinking-enabled form first, then degrade gracefully.
        for extra in ({"enable_thinking": True}, {}):
            try:
                out = self.tok.apply_chat_template(messages, **(kwargs | extra))
                return list(out)
            except Exception as e:  # noqa: BLE001
                last_err = e
        raise RuntimeError(f"apply_chat_template failed: {last_err}") from last_err


def make_tokenizer(impl: str, model_dir: str | None):
    if impl == "char":
        return CharTokenizer()
    if impl == "exl3":
        if not model_dir:
            raise SystemExit("--model-dir is required for --tokenizer-impl exl3")
        return Exl3Tokenizer(model_dir)
    if impl == "hf":
        if not model_dir:
            raise SystemExit("--model-dir is required for --tokenizer-impl hf")
        return HFTokenizer(model_dir)
    # auto: prefer HF, then native ExLlamaV3 tokenizer, then char fallback
    if model_dir:
        try:
            return HFTokenizer(model_dir)
        except Exception as e_hf:  # noqa: BLE001
            try:
                tok = Exl3Tokenizer(model_dir)
                print(f" -- Using native ExLlamaV3 tokenizer (vocab={tok.vocab_size})", flush=True)
                return tok
            except Exception as e_exl3:  # noqa: BLE001
                print(f" !! HF ({e_hf}) & ExLlamaV3 ({e_exl3}) tokenizers unavailable; falling back to byte tokenizer", flush=True)
    return CharTokenizer()


# ---------------------------------------------------------------------------
# FS-BoN chat formatting
# ---------------------------------------------------------------------------
def fsbon_messages(row: dict) -> tuple[list[dict], list | None]:
    """Qwen4 chat messages for one FS-BoN trace (mirrors train_thinking_lora.py)."""
    messages: list[dict] = []
    system = (row.get("system") or "").strip()
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": row.get("prompt") or ""})

    reasoning = (row.get("reasoning") or "").strip()
    content = (row.get("content") or "").strip()
    if reasoning:
        assistant = f"🤔\n{reasoning}\n</think>\n\n{content}"
    else:
        assistant = f"🤔\n\n</think>\n\n{content}"

    tool_calls = row.get("tool_calls") or row.get("tools_called")
    if tool_calls:
        assistant += "\n\n" + json.dumps(tool_calls, ensure_ascii=False, indent=None)
    messages.append({"role": "assistant", "content": assistant})

    tool_result = row.get("tool_result") or row.get("tool_output")
    if tool_result is not None:
        if not isinstance(tool_result, str):
            tool_result = json.dumps(tool_result, ensure_ascii=False)
        messages.append({"role": "tool", "content": tool_result})
    return messages, row.get("tools")


def stratified_traces(rows: list[dict], seed: int) -> list[dict]:
    """Round-robin across categories so every family (code/math/tool/easy/replay) is represented."""
    by_cat: dict[str, list[dict]] = {}
    for r in rows:
        by_cat.setdefault(r.get("cat") or "misc", []).append(r)
    rng = random.Random(seed)
    for cat in by_cat:
        rng.shuffle(by_cat[cat])
    cats = sorted(by_cat)
    out = []
    i = 0
    while any(by_cat.values()):
        cat = cats[i % len(cats)]
        if by_cat[cat]:
            out.append(by_cat[cat].pop())
        i += 1
    return out


def pack_traces(traces: list[list[int]], rows: int, cols: int) -> list[tuple[list[int], int]]:
    """Concatenate tokenized traces into fixed-width rows. Returns (row_tokens, length)."""
    packed: list[tuple[list[int], int]] = []
    buf: list[int] = []
    for t in traces:
        # A single trace longer than a row is split, keeping the continuation.
        while len(t) > cols:
            chunk, t = t[:cols], t[cols:]
            if buf:
                take = cols - len(buf)
                buf += chunk[:take]
                packed.append((buf, len(buf)))
                chunk = chunk[take:]
                buf = []
            if chunk:
                packed.append((chunk, len(chunk)))
            if len(packed) >= rows:
                return packed[:rows]
        buf.extend(t)
        while len(buf) >= cols:
            packed.append((buf[:cols], cols))
            buf = buf[cols:]
            if len(packed) >= rows:
                return packed[:rows]
    if buf and len(packed) < rows:
        packed.append((buf, len(buf)))
    return packed[:rows]


# ---------------------------------------------------------------------------
# Stock corpus processing (mirrors ExLlamaV3's calibration_data processors)
# ---------------------------------------------------------------------------
def _stock_articles(name: str, text: str, rng: random.Random) -> list[str]:
    if name == "wiki":
        arts = [a[a.find("\n") + 1:] for a in text.split("</doc>\n")]
        return [a for a in arts if len(a) > 50]
    if name in ("c4", "multilingual"):
        lines = [line for line in text.split("\n") if not line.isspace()]
        rng.shuffle(lines)
        return lines
    if name == "tiny":
        return [a.strip() for a in text.split("<|endoftext|>") if a.strip()]
    return [text]


def stock_rows(name: str, text: str, rows: int, cols: int, tokenizer, rng: random.Random) -> list[tuple[list[int], int]]:
    out: list[tuple[list[int], int]] = []
    buf: list[int] = []
    for art in _stock_articles(name, text, rng):
        buf.extend(tokenizer.encode(art))
        while len(buf) >= cols:
            out.append((buf[:cols], cols))
            buf = buf[cols:]
            if len(out) >= rows:
                return out
    if buf and len(out) < rows:
        out.append((buf, len(buf)))
    return out[:rows]


def random_rows(rows: int, cols: int, vocab_size: int, seed: int) -> list[tuple[list[int], int]]:
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, max(vocab_size, 1), (rows, cols), generator=g, dtype=torch.long)
    return [(ids[i].tolist(), cols) for i in range(rows)]


# ---------------------------------------------------------------------------
# Row allocation
# ---------------------------------------------------------------------------
def allocate(total: int, ratios: dict[str, float]) -> dict[str, int]:
    """Largest-remainder allocation of ``total`` rows over ``ratios`` (at least 1 for nonzero shares)."""
    ssum = sum(v for v in ratios.values() if v > 0) or 1.0
    raw = {k: total * v / ssum for k, v in ratios.items()}
    out = {k: int(v) for k, v in raw.items()}
    for k, v in raw.items():
        if v > 0:
            out[k] = max(out[k], 1)
    used = sum(out.values())
    if used < total:
        order = sorted(raw, key=lambda k: (raw[k] - int(raw[k])), reverse=True)
        for k in order:
            if used >= total:
                break
            out[k] += 1
            used += 1
    elif used > total:
        order = sorted(out, key=lambda k: out[k], reverse=True)
        while used > total:
            for k in order:
                if used <= total:
                    break
                if out[k] > 1:
                    out[k] -= 1
                    used -= 1
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default=None, help="HF model/tokenizer directory")
    ap.add_argument("--fsbon-jsonl", default=os.path.join(REPO_ROOT, "training", "tier1_fsbon_dataset.jsonl"))
    ap.add_argument("--stock-dir", default=None, help="ExLlamaV3 standard_cal_data directory (auto-discovered)")
    ap.add_argument("--cal-rows", type=int, default=128)
    ap.add_argument("--cal-cols", type=int, default=4096)
    ap.add_argument("--fsbon-ratio", type=float, default=0.55, help="fraction of rows from FS-BoN traces")
    ap.add_argument("--random-vocab-frac", type=float, default=0.05, help="fraction of rows of uniform random vocab (lm_head / rare experts)")
    ap.add_argument("--out", default="nariq_cal_qwen4.safetensors")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokenizer-impl", choices=("auto", "hf", "exl3", "char"), default="auto")
    ap.add_argument("--dry-run", action="store_true", help="validate inputs and print the mix without tokenizing")
    ap.add_argument("--allow-missing-stock", action="store_true", help="redistribute stock rows to FS-BoN if the corpus is absent")
    args = ap.parse_args()

    if not (0.0 < args.fsbon_ratio < 1.0):
        raise SystemExit("--fsbon-ratio must be in (0, 1)")
    if not (0.0 <= args.random_vocab_frac < 1.0 - args.fsbon_ratio):
        raise SystemExit("--random-vocab-frac must leave room for the stock text mix")
    if args.cal_rows < 1 or args.cal_cols < 1:
        raise SystemExit("--cal-rows/--cal-cols must be positive")

    with open(args.fsbon_jsonl, encoding="utf-8") as f:
        fsbon = [json.loads(line) for line in f if line.strip()]
    if not fsbon:
        raise SystemExit(f"no traces in {args.fsbon_jsonl}")

    stock_dir = find_stock_dir(args.stock_dir)
    if stock_dir is None and not args.allow_missing_stock:
        raise SystemExit(
            "ExLlamaV3 standard_cal_data not found: pass --stock-dir, set NARIQ_STOCK_DIR, "
            "or use --allow-missing-stock"
        )

    fsbon_rows = int(round(args.cal_rows * args.fsbon_ratio))
    rand_rows = int(round(args.cal_rows * args.random_vocab_frac))
    stock_rows_total = args.cal_rows - fsbon_rows - rand_rows
    if stock_dir is None:
        fsbon_rows += stock_rows_total
        stock_rows_total = 0
    stock_alloc = allocate(stock_rows_total, STOCK_WEIGHTS) if stock_rows_total else {}

    print("=== NariQ calibration mix ===", flush=True)
    print(f"  fsbon-jsonl : {os.path.abspath(args.fsbon_jsonl)}  ({len(fsbon)} traces)", flush=True)
    print(f"  stock-dir   : {stock_dir or '<missing>'}", flush=True)
    print(f"  rows        : {args.cal_rows} x {args.cal_cols} tokens", flush=True)
    print(f"  FS-BoN      : {fsbon_rows:3d} rows ({fsbon_rows / args.cal_rows:.1%})", flush=True)
    for k, v in stock_alloc.items():
        print(f"  stock {k:12s}: {v:3d} rows", flush=True)
    print(f"  random-vocab: {rand_rows:3d} rows ({rand_rows / args.cal_rows:.1%})", flush=True)
    print(f"  QSA sparse rows (>{QSA_SPARSE_THRESHOLD} tokens): "
          f"{'all' if args.cal_cols > QSA_SPARSE_THRESHOLD else 'none'} (cal-cols={args.cal_cols})", flush=True)
    if args.dry_run:
        print("Dry run: inputs valid, nothing written.", flush=True)
        return

    tokenizer = make_tokenizer(args.tokenizer_impl, args.model_dir)
    rng = random.Random(args.seed)

    # 1) FS-BoN traces -> chat template -> packed rows
    traces = []
    for row in stratified_traces(fsbon, args.seed):
        msgs, tools = fsbon_messages(row)
        try:
            traces.append(tokenizer.apply_chat_template(msgs, tools=tools))
        except Exception as e:  # noqa: BLE001
            print(f" !! Skipping trace {row.get('id')}: {e}", flush=True)
    if not traces:
        raise SystemExit("no FS-BoN trace could be templated")
    fsbon_packed = pack_traces(traces, fsbon_rows, args.cal_cols)
    if len(fsbon_packed) < fsbon_rows:
        # Cycle the trace list until the quota is met (duplicates are harmless for calibration).
        while len(fsbon_packed) < fsbon_rows:
            more = pack_traces(traces, fsbon_rows - len(fsbon_packed), args.cal_cols)
            if not more:
                break
            fsbon_packed += more
    if len(fsbon_packed) < fsbon_rows:
        print(f" !! Only {len(fsbon_packed)} FS-BoN rows available (requested {fsbon_rows})", flush=True)

    # 2) Stock text mix
    stock_packed: list[tuple[list[int], int]] = []
    if stock_rows_total:
        for name, count in stock_alloc.items():
            path = os.path.join(stock_dir, STOCK_FILES[name])
            if count <= 0 or not os.path.exists(path):
                continue
            with open(path, encoding="utf-8") as f:
                text = f.read()
            stock_packed += stock_rows(name, text, count, args.cal_cols, tokenizer, rng)

    # 3) Uniform random-vocab rows
    rand_packed = random_rows(rand_rows, args.cal_cols, getattr(tokenizer, "random_vocab_hi", tokenizer.vocab_size), args.seed)

    all_rows = fsbon_packed + stock_packed + rand_packed
    rows = min(len(all_rows), args.cal_rows)
    if rows < args.cal_rows:
        print(f" !! Only {rows} rows could be built (requested {args.cal_rows})", flush=True)
    all_rows = all_rows[:rows]

    input_ids = torch.zeros((rows, args.cal_cols), dtype=torch.long)
    lengths = torch.zeros(rows, dtype=torch.long)
    for i, (ids, n) in enumerate(all_rows):
        n = min(n, args.cal_cols, len(ids))
        input_ids[i, :n] = torch.tensor(ids[:n], dtype=torch.long)
        lengths[i] = n

    assert input_ids.shape == (rows, args.cal_cols)
    assert int(lengths.min()) >= 1 and int(lengths.max()) <= args.cal_cols
    if tokenizer.vocab_size and int(input_ids.max()) >= tokenizer.vocab_size:
        raise SystemExit(f"token id {int(input_ids.max())} >= vocab size {tokenizer.vocab_size}")

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    from safetensors.torch import save_file
    save_file(
        {"input_ids": input_ids, "lengths": lengths},
        args.out,
        metadata={"format": "pt", "builder": "exl3_v5/build_nariq_cal.py"},
    )
    n_sparse = int((lengths > QSA_SPARSE_THRESHOLD).sum())
    print(
        f"Saved -> {os.path.abspath(args.out)}  input_ids={tuple(input_ids.shape)} {input_ids.dtype}, "
        f"lengths mean={lengths.float().mean():.0f}, QSA-sparse rows={n_sparse}/{rows}",
        flush=True,
    )


if __name__ == "__main__":
    main()
