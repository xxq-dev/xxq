# xxq benchmark

One entry point: [`bench.py`](bench.py). It starts the real `xxq serve` HTTP server, sends real `/v1/chat/completions` requests with greedy decoding (`temperature=0`), and reports engine-measured prefill/decode throughput with wall/TTFT and cache hit stats.

```bash
# Quick smoke (4k + 32k, both domains; ~2-3 min + startup)
python3 benchmark/bench.py --model ~/models/Qwen4-35B-A3B-GSQ-RCO-GGUF --profile quick

# Long-context table (256k, 512k coding)
python3 benchmark/bench.py --model ~/models/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  --contexts 256k,512k --domains coding --decode-tokens 192 \
  --forecaster ~/models/Qwen4-35B-A3B-Qwen4-35B-A3B-GSQ-RCO-FORECASTER/qwen4-35b-a3b-gsq-rco-forecaster-v1.xxqf1

# Standard table (4k, 32k, 128k, 200k; both domains)
python3 benchmark/bench.py --model ~/models/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  --profile standard --decode-tokens 192 \
  --forecaster ~/models/Qwen4-35B-A3B-Qwen4-35B-A3B-GSQ-RCO-FORECASTER/qwen4-35b-a3b-gsq-rco-forecaster-v1.xxqf1

# Custom contexts/domains
python3 benchmark/bench.py --model DIR --contexts 4k,32k,200k --domains coding,prose --repeats 1
```

- Profiles: `quick` = `4k,32k`; `standard` = `4k,32k,128k,200k`; `full` = `4k,32k,128k,200k,300k,512k`. Contexts can be any of `4k,16k,32k,64k,128k,200k,256k,300k,512k`.
- Each context restarts the server with that exact `--max-context`, so KV and expert-cache sizing reflect it.
- `--mtp` defaults to `0` (off; matching the server default). `--forecaster`, `--dflash2`, `--draft-w`, `--experts`, `--ram-experts`, `--kv-fp16`, `--vision`, `--vision-path PATH`, `--image PATH`, `--prose-file`, `--json`, `--dry-run` are supported. Text runs use `--no-vision` unless `--vision`/`--vision-path` is passed; `--image PATH` enables vision and adds one image request per context.
- One unmeasured warm request runs before measured requests to settle tokenizer/page cache. `decode-tok/s` is engine decode time for the requested greedy tokens; `prefill-tok/s` is engine prefill time for the full prompt; `TTFT` and `Wall` include tokenization/HTTP.
- Corpora are built from the local source/prose corpus with xxq's tokenizer; `coding` is unique at all profiled lengths (`unique_ratio=1.00`), `prose` wraps beyond ~119k unique tokens unless `--prose-file` is supplied.
- Results are saved under `/tmp/xxq-bench/results/<timestamp>-<label>/` (`summary.md`, `summary.json`, per-context server logs and metrics JSONL).
