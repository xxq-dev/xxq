#!/usr/bin/env python3
"""Mini-fixture test for xxq-pack: builds a small synthetic checkpoint, packs, and verifies every byte."""
import json, os, shutil, struct, subprocess, sys, tempfile, hashlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "xxq-pack")

def write_safetensors(path, tensors):
    hdr = {}
    data = bytearray()
    for name, (dtype, shape, payload) in tensors.items():
        off0 = len(data)
        data += payload
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off0, len(data)]}
    h = json.dumps(hdr, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        f.write(data)
    return {name: bytes(payload) for name, (_, _, payload) in tensors.items()}

def tensor_bytes_for(name):
    # deterministic distinct bytes per tensor
    seed = hashlib.sha256(name.encode()).digest()
    def gen(n):
        out = bytearray()
        c = seed
        while len(out) < n:
            c = hashlib.sha256(c).digest()
            out += c
        return bytes(out[:n])
    if name.endswith(".trellis"): n = 524288
    elif name.endswith(".suh"):
        n = 1024 if ".down_proj." in name else 4096
    elif name.endswith(".svh"):
        n = 4096 if ".down_proj." in name else 1024
    elif name.endswith(".mul1"): n = 4
    else: n = 4096
    return gen(n)

def make_fixture(d):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump({"architectures": ["Qwen4MoeForConditionalGeneration"], "text_config": {"max_position_embeddings": 1048576}}, f)
    with open(os.path.join(d, "quantization_config.json"), "w") as f:
        json.dump({"bits": 4.04, "head_bits": 6, "mtp_bits": 4, "codebook": "mul1"}, f)
    ts = {}
    wm = {}
    # dense tensor
    ts["model.language_model.hyper_connection_mixer.hc_norm.weight"] = ("F16", [2048], tensor_bytes_for("dense_hc"))
    wm["model.language_model.hyper_connection_mixer.hc_norm.weight"] = "model-00001-of-00001.safetensors"
    # embed
    ts["model.language_model.embed_tokens.weight"] = ("BF16", [4, 2048], tensor_bytes_for("embed"))
    wm["model.language_model.embed_tokens.weight"] = "model-00001-of-00001.safetensors"
    # lm_head
    for part, shape in [("trellis", [1, 1, 1]), ("suh", [1]), ("svh", [1]), ("mul1", [])]:
        name = f"lm_head.{part}"; ts[name] = ("I16", shape, tensor_bytes_for(name)); wm[name] = "model-00001-of-00001.safetensors"
    # experts: 2 layers x 2 experts
    for l in range(2):
        for e in range(2):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                for part in ("trellis", "suh", "svh", "mul1"):
                    name = f"model.language_model.layers.{l}.mlp.experts.{e}.{proj}.{part}"
                    ts[name] = ("I16", [1], tensor_bytes_for(name)); wm[name] = "model-00001-of-00001.safetensors"
        # layer dense
        name = f"model.language_model.layers.{l}.linear_attn.norm.weight"
        ts[name] = ("BF16", [128], tensor_bytes_for(name)); wm[name] = "model-00001-of-00001.safetensors"
    # mtp, vision
    for name in ["mtp.fc_hidden.suh", "mtp.pre_fc_norm_hidden.weight"]:
        ts[name] = ("F16", [8], tensor_bytes_for(name)); wm[name] = "model-00001-of-00001.safetensors"
    for name in ["model.visual.blocks.0.attn.proj.weight", "model.visual.blocks.0.attn.proj.bias"]:
        ts[name] = ("F16", [8], tensor_bytes_for(name)); wm[name] = "model-00001-of-00001.safetensors"
    blobs = write_safetensors(os.path.join(d, "model-00001-of-00001.safetensors"), ts)
    with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": wm}, f)
    # ngram file: 2 shards x 130 rows x 66B + 4 aux tensors
    nts = {}
    nblobs = {}
    aux_names = [
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.head_bias",
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.head_offsets",
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.head_vocab_sizes",
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.head_weight",
    ]
    for i, name in enumerate(aux_names):
        nts[name] = ("F16", [4], bytes([i]) * 8)
        nblobs[name] = nts[name][2]
    shard_rows = 130
    for s in range(2):
        name = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.trellis"
        payload = bytes([(s * 73 + r * 17 + c * 13) & 255 for r in range(shard_rows) for c in range(66)])
        nts[name] = ("I16", [shard_rows, 33], payload)
        nblobs[name] = payload
    blobs.update(write_safetensors(os.path.join(d, "ngram_embedding.safetensors"), nts))
    return blobs, shard_rows

def main():
    tmp = tempfile.mkdtemp(prefix="xxq_pack_test_")
    try:
        model_dir = os.path.join(tmp, "model")
        pack_dir = os.path.join(tmp, "pack")
        blobs, rows = make_fixture(model_dir)
        out = subprocess.check_output([BIN, "inspect", model_dir], text=True)
        print(out.strip())
        subprocess.check_call([BIN, "pack", model_dir, pack_dir])
        # verify structure using external manifest
        subprocess.check_call([BIN, "verify", pack_dir])
        pack_file = os.path.join(pack_dir, "model.xxq")
        with open(pack_file, "rb") as f:
            data = f.read()
        assert data[:8] == b"XXQPACK1"
        version, hsz, mlen, moff, total = struct.unpack_from("<IQQQQ", data, 8)
        assert version == 1 and hsz == 4096 and total == len(data), (version, hsz, total, len(data))
        manifest = json.loads(data[moff:moff + mlen].decode())
        print("sections:", {k: (v["offset"], v["size"]) for k, v in manifest["sections"].items()})
        # verify dense tensor bytes
        for secname in ("dense", "embed", "lm_head", "mtp", "vision", "ple_aux"):
            sec = manifest["sections"][secname]
            for name, meta in sec["tensors"].items():
                got = data[meta["offset"]:meta["offset"] + meta["size"]]
                assert got == blobs[name], f"byte mismatch in {secname}/{name}"
                assert meta["offset"] % 4096 == 0, f"unaligned {name}"
        # verify expert record layout
        ex = manifest["sections"]["experts"]
        assert ex["n_layers"] == 2 and ex["n_experts"] == 2 and ex["record_size"] == 1589248
        layout = ex["layout"]
        for l in range(2):
            for e in range(2):
                rec_off = ex["offset"] + (l * 2 + e) * ex["record_size"]
                rec = data[rec_off:rec_off + ex["record_size"]]
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    for part in ("trellis", "suh", "svh", "mul1"):
                        name = f"model.language_model.layers.{l}.mlp.experts.{e}.{proj}.{part}"
                        off = layout[f"{proj.split('_')[0]}_{part}"]
                        size = len(blobs[name])
                        assert rec[off:off + size] == blobs[name], f"expert mismatch {name}"
        # padding in small block must be zero
        # verify PLE pages
        ple = manifest["sections"]["ple_pages"]
        assert ple["rows_per_page"] == 62 and ple["row_bytes"] == 66 and ple["page_bytes"] == 4096
        assert ple["n_shards"] == 2 and ple["rows_per_shard"] == rows
        assert ple["pages_per_shard"] == (rows + 61) // 62
        for s in range(2):
            name = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.trellis"
            src = blobs[name]
            for p in range(ple["pages_per_shard"]):
                page = data[ple["offset"] + (s * ple["pages_per_shard"] + p) * 4096:
                            ple["offset"] + (s * ple["pages_per_shard"] + p + 1) * 4096]
                r0 = p * 62
                n = min(62, rows - r0)
                assert page[:n * 66] == src[r0 * 66:(r0 + n) * 66], f"PLE mismatch shard {s} page {p}"
                assert page[n * 66:] == b"\x00" * (4096 - n * 66), f"PLE pad mismatch shard {s} page {p}"
        # verify hashes of sections from external manifest
        with open(os.path.join(pack_dir, "manifest.json")) as f:
            em = json.load(f)
        for secname, sec in em["sections"].items():
            h = hashlib.sha256(data[sec["offset"]:sec["offset"] + sec["size"]]).hexdigest()
            assert h == sec["sha256"], f"sha mismatch {secname}"
        print("ALL PACK TESTS PASSED")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

if __name__ == "__main__":
    main()
