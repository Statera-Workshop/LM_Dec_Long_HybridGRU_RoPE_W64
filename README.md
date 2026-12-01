# LM_Dec_Long_HybridGRU_RoPE_W64

HybridGRU_RoPE_W64 - Long family, decoder-only byte-level language model, standardised in the Statera Working Group Language Model library.

## Status

- Verification level: **Benchmarked**
- Failure class: Note: window 64 gives length-general state tracking (0.76-0.78 short, 0.89-0.92 long at 8192)

## Provenance

- Source repository: (new) hybrid: GRU + local and global attention
- Upstream / license: lucidrains/x-transformers (MIT), pip 2.31.7 + torch.nn

## Differences from the source ([Unified] protocol)

- window-size sweep: hyb_gru_rope with attention limited to the last 64 tokens

All models share one protocol: 256-byte vocabulary, dim 512, 6 layers, 8 heads x 64, Adam 2e-4 with 200 warm-up steps, gradient clip 0.5, bf16 autocast (automatic fp32 fallback). Numbers rank structures under one budget on one GPU (RTX 3070 Ti 8 GB); they do not reproduce paper results.

## Results

- Parameters: 20.74 M
- Causality check: pass (largest change of earlier outputs 0.0e+00)
- Overfit check (4 x 256 bytes): 5.689 -> 0.001 nats, pass
- LM-02 enwik8 (200M tokens): valid 1.488 / test 1.488 bits per byte
- LM-02 enwik8 (200M tokens, seed 2): valid 1.486 / test 1.482 bits per byte
- LM-02 enwik8 (200M tokens, seed 3): valid 1.484 / test 1.482 bits per byte
- LM-02 enwik8 (1B tokens): valid 1.421 / test 1.434 bits per byte
- LM-02 (enwik9, 1B tokens): valid 1.248 / test 1.240 bits per byte
- LM-05 recall `lm05v3`: 4 pairs @ 512: 0.01 (keys removed 0.02); 4 pairs @ 2048: 0.01 (keys removed 0.02); 16 pairs @ 512: 0.02 (keys removed 0.01); 16 pairs @ 2048: 0.02 (keys removed 0.02)
- LM-06 memory update `lm06`: @512: latest 0.32, unchanged 0.02, stale 0.01; @2048: latest 0.03, unchanged 0.02, stale 0.01

## Tests

- check: data counts, causality (no look-ahead, outputs use the current byte), parameters
- scaling: peak GPU memory and time vs length 512-8192
- overfit: memorise 4 x 256 bytes below 0.5 nats
- LM-02: enwik8 next-byte prediction (bits per byte)
- LM-05: long-horizon key-value recall with key-removed control (v3: distinct queries)
- LM-06: memory update - latest value vs stale value after a key is reassigned

## Run

```bash
pip install torch==2.5.1 einops numpy
python run.py check hyb_gru_rope_w64
python run.py lm02 hyb_gru_rope_w64      # enwik8 is downloaded to data/ on first use
```
