# LES in this llama.cpp branch

This branch integrates the LES (Lookahead Expert Scheduling) runtime from
`llama.cpp-omni` into upstream `llama.cpp`.

The runtime consists of:

- reading `les.moe.version`, `les.moe.layout` and `les.moe.requires`, and the
  `blk.N.moe_exps_packed.weight` expert carriers
- streaming routed experts through a slot bank (`--moe-slot-bank N`)
- optional per-layer decode windows and lookahead prefetch
- mapping expert carriers in place when no slot bank is given
- optional trained expert predictor (`--moe-predictor`, only affects prefetch)

Supported architecture: `minicpm5_moe`.

The full LES format document and the `convert_les_gguf.py` tool remain in
`llama.cpp-omni` and are not part of this branch.

## Build

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON
cmake --build build -j --target llama-completion llama-server
```

## Run

Mapped in place (no slot bank, experts stay in the file mapping):

```sh
llama-completion -m MiniCPM5-15B-A2_5B-Q4_K_M-LCO.gguf \
    -p "The capital of France is" -n 8 -c 512 -b 512 -ub 512
```

Slot bank with the MiniCPM profile:

```sh
LLAMA_MOE_DECODE_WINDOW=44 \
LLAMA_MOE_LAYER_WINDOWS=0:128 \
LLAMA_MOE_LOOKAHEAD_PREFETCH=1 \
LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8 \
llama-completion -m MiniCPM5-15B-A2_5B-Q4_K_M-LCO.gguf \
    -p "The capital of France is" -n 8 -c 512 -b 512 -ub 512 \
    --moe-slot-bank 320
```

The same options and environment variables work with `llama-server`.

- `--moe-slot-bank N` streams experts through N resident slots. A non-zero bank
  is rejected when the file declares no `les.moe.layout`. mmap is disabled for
  this load so the expert tensors are backed by ordinary allocations.
- `--moe-predictor` uses the trained predictor tensors in the file. A file
  without them is rejected; prefetch never changes the output.
- `LLAMA_MOE_DECODE_WINDOW` enables single-token decode windows. `auto` uses
  `bank / number of routed layers`; `0` or unset disables windows.
- `LLAMA_MOE_LAYER_WINDOWS` overrides window widths per routed-layer ordinal,
  e.g. `0:128,1:80`.
- `LLAMA_MOE_LOOKAHEAD_PREFETCH` turns on next-layer expert prediction and
  prefetch. `LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH` sets the predicted count
  (default 8). Prefetch is on by default when decode windows are enabled; set
  the variable to `0` to turn it off.
- `LLAMA_MOE_IO_THREADS` sets the number of parallel read threads (default 4).

`LLAMA_MOE_PREFILL_PREFETCH` and `LLAMA_MOE_WINDOWS_SHARE_BANK` from the
desktop profile are not part of the trimmed runtime and are ignored. Decode
windows always use one shared LRU.

## Scope notes

- The `llama-quantize` LES writer, the converter tool and the long format
  documents are not part of this branch.
- LES hooks are ported for `minicpm5_moe` only.
- Decode windows apply to single-token decode. Batches with more than one token
  use the shared prefill view.
- Lookahead prefetch and the trained expert predictor are active only when
  decode windows are enabled. Without windows the slot bank still runs, but
  every decode step reads its experts from storage.
- Prewarm, park/unpark, deferred matmul split and diagnostic sweep files are not
  included.
