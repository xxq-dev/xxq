# Supported Models

| Model | Checkpoint | Architecture | Modalities | Quant | Size |
|---|---|---|---|---|---|
| Qwen4-35B-A3B (GGUF) | [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | 35B total / 3B active MoE, 40 layers | Text + image (separate mmproj GGUF) | IQ3_XXS GGUF (GSQ-RCO) | ~15 GiB (+0.6 GiB mmproj) |
| Qwen4-35B-A3B (EXL3) | [Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB) | 35B total / 3B active MoE, 40 layers | Text + image (built-in BF16 vision tower) | EXL3 v3 | ~29 GiB |

Both checkpoints are loaded in place; no conversion, repacking or re-quantization.

## GGUF (GSQ-RCO IQ3_XXS)

Download the GGUF files from the model repository into a directory with this layout:

```text
Qwen4-35B-A3B-GSQ-RCO-GGUF/
  Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf   # main weights (qwen4exp)
  mmproj-Qwen4-35B-A3B-Q8_0.gguf                     # optional vision projector (Qwen4 mmproj GGUF)
  ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf                # PLE n-gram table
  tokenizer/                                          # tokenizer.json, vocab/merges, chat_template.jinja
```

- The Qwen4 `mmproj-*.gguf` vision projector is optional. If it sits next to the main GGUF, `--vision` auto-detects it; pass `--vision PATH` to use a projector elsewhere, or `--no-vision` to disable image input. Use `--vision` for the EXL3 checkpoint's built-in vision tower.
- MTP weights are read from the main GGUF's final `blk.40` layer (`nextn_predict_layers=1`); the separate `MTP/dflash-...gguf` draft file is not loaded by this build.
- The PLE (`ngram/`) GGUF is required; rows are read on demand through the generic model source.

## EXL3 v3

```bash
pip install -U "huggingface_hub[cli]"
hf download Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB --local-dir ~/models/Qwen4-35B-A3B-EXL3-v3-24GB
```

Required files in the directory:

- `config.json`
- `model-*.safetensors` + `model.safetensors.index.json` (or `model.safetensors`)
- `tokenizer.json`
- `ngram_embedding.safetensors`

## Auto-detection

When `--model` is omitted, `xxq serve` checks `$XXQ_MODEL`, then the current directory, `~/models/<name>` and `~/<name>` for:
`Qwen4-35B-A3B-GSQ-RCO-GGUF` and `Qwen4-35B-A3B-EXL3-v3-24GB`.

API model ID: `qwen4-35b-a3b-xxq`.
