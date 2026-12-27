# Supported Models

| Model | Checkpoint | Architecture | Modalities | Quant | Size |
|---|---|---|---|---|---|
| Qwen4-35B-A3B | [Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB) | 35B total / 3B active MoE, 40 layers | Text + image (BF16 vision tower) | EXL3 v3 | ~29 GiB |

## Download

```bash
pip install -U "huggingface_hub[cli]"
hf download Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB --local-dir ~/models/Qwen4-35B-A3B-EXL3-v3-24GB
```

Direct link: <https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB>

## Checkpoint requirements

Safetensors loaded in place; no conversion or repacking.

Required files:
- `config.json`
- `model-*.safetensors` + `model.safetensors.index.json` (or `model.safetensors`)
- `tokenizer.json`
- `ngram_embedding.safetensors`

Auto-detected paths when `--model` is omitted: `$XXQ_MODEL`, `./`, `./Qwen4-35B-A3B-EXL3-v3-24GB`, `~/models/Qwen4-35B-A3B-EXL3-v3-24GB`, `~/Qwen4-35B-A3B-EXL3-v3-24GB`.

API model ID: `qwen4-35b-a3b-xxq`.
