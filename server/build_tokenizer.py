#!/usr/bin/env python3
"""Build an xxq-compatible serve tokenizer directory from the Qwen4 HF tokenizer.json.

The HF tokenizer.json carries 248,044 base ranks plus 33 added special tokens; the model's vocab_size
is 248,320, so ids 248,077..248,319 are reserved slots filled with unique placeholder strings here.
Writes vocab.json, merges.txt, token_type.json, tokenizer.json (xxq serve tokenizer metadata) and
copies the chat template given with --template.

usage: build_tokenizer.py --tokenizer-json FILE [--config-json FILE] --template chat_template.jinja --out DIR
       build_tokenizer.py --model-dir DIR --template chat_template.jinja --out DIR
"""
import argparse
import json
import pathlib
import shutil


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="")
    ap.add_argument("--tokenizer-json", default="")
    ap.add_argument("--config-json", default="")
    ap.add_argument("--template", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    md = pathlib.Path(a.model_dir) if a.model_dir else None
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tj_path = pathlib.Path(a.tokenizer_json) if a.tokenizer_json else md / "tokenizer.json"
    tj = json.loads(tj_path.read_text(encoding="utf-8"))
    m = tj["model"]
    vocab = m["vocab"]
    added = tj.get("added_tokens", [])
    cfg_path = pathlib.Path(a.config_json) if a.config_json else (md / "config.json" if md else None)
    if cfg_path is not None and cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg = cfg.get("text_config", cfg)
    else:
        cfg = {}
    vocab_size = int(cfg.get("vocab_size", 248320))
    added_by_content = {x["content"]: int(x["id"]) for x in added}
    eos = added_by_content.get("<|im_end|>", int(cfg.get("eos_token_id", 248046)))
    bos = added_by_content.get("<|endoftext|>", int(cfg.get("bos_token_id", 248044)))
    maxid = max(max(vocab.values()), max((x["id"] for x in added), default=0), vocab_size - 1)
    tokens = [None] * (maxid + 1)
    types = [1] * (maxid + 1)
    for tok, i in vocab.items():
        tokens[i] = tok
    for x in added:
        tokens[x["id"]] = x["content"]
        types[x["id"]] = 3 if x.get("special") else 4
    for i in range(len(tokens)):
        if tokens[i] is None:
            tokens[i] = f"<|reserved_token_{i}|>"
            types[i] = 3
    if len(set(tokens)) != len(tokens):
        raise SystemExit("duplicate token strings after filling reserved slots")
    (out / "vocab.json").write_text(json.dumps({t: i for i, t in enumerate(tokens)}, ensure_ascii=False),
                                    encoding="utf-8")
    merges = [mg if isinstance(mg, str) else " ".join(mg) for mg in m["merges"]]
    (out / "merges.txt").write_text("\n".join(merges), encoding="utf-8")
    (out / "token_type.json").write_text(json.dumps(types), encoding="utf-8")
    meta = {
        "pre": "qwen35",
        "vocab_size": len(tokens),
        "n_merges": len(merges),
        "special_ids": {
            "tokenizer.ggml.eos_token_id": eos,
            "tokenizer.ggml.bos_token_id": bos,
            "tokenizer.ggml.padding_token_id": bos,
        },
        "add_bos_token": False,
        "ignore_merges": True,
    }
    (out / "tokenizer.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    shutil.copyfile(a.template, out / "chat_template.jinja")
    print(f"wrote {out}: tokens={len(tokens)} merges={len(merges)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
