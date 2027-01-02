#!/usr/bin/env python3
"""Exercise the actual CLAD and confidence graphs with locally generated weights.

No network, numpy, model download or quality/throughput claim. GGUF v3 F32
fixture is four layers with a byte-token vocabulary and a mask token.
"""
import argparse
import json
import pathlib
import random
import struct
import subprocess
import tempfile


def string(value):
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def pad(data):
    return data + bytes((-len(data)) % 32)


def write_fixture(path):
    tokens = ["<unk>", "<s>", "</s>", "<mask>", "<|im_start|>", "<|im_end|>", "▁"]
    tokens += [f"<0x{i:02X}>" for i in range(256)]
    kv = []

    def scalar(key, code, payload):
        kv.append(string(key) + struct.pack("<I", code) + payload)

    def integer(key, value):
        scalar(key, 4, struct.pack("<I", value))

    def text(key, value):
        scalar(key, 8, string(value))

    def array(key, code, values):
        scalar(key, 9, struct.pack("<IQ", code, len(values)) + b"".join(values))

    text("general.architecture", "llada")
    text("general.name", "KILN deterministic synthetic LLaDA graph fixture")
    for key, value in {
        "context_length": 512, "embedding_length": 32, "block_count": 4,
        "feed_forward_length": 64, "attention.head_count": 4,
        "attention.head_count_kv": 4, "rope.dimension_count": 8,
    }.items():
        integer("llada." + key, value)
    scalar("llada.rope.freq_base", 6, struct.pack("<f", 10000.0))
    scalar("llada.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 1e-5))
    text("tokenizer.ggml.model", "llama")
    array("tokenizer.ggml.tokens", 8, [string(t) for t in tokens])
    array("tokenizer.ggml.scores", 6, [struct.pack("<f", 0.0)] * len(tokens))
    array("tokenizer.ggml.token_type", 5,
          [struct.pack("<i", t) for t in [2, 3, 3, 4, 3, 3, 1] + [6] * 256])
    for key, value in {"bos_token_id": 1, "eos_token_id": 2, "unknown_token_id": 0, "mask_token_id": 3}.items():
        integer("tokenizer.ggml." + key, value)
    text("tokenizer.chat_template",
         "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}")
    scalar("diffusion.shift_logits", 7, b"\0")

    weights = []
    rng = random.Random(42)

    def weight(name, dims, norm=False):
        count = 1
        for dim in dims:
            count *= dim
        values = [1.0] * count if norm else [rng.gauss(0, 0.15) for _ in range(count)]
        weights.append((name, dims, struct.pack(f"<{count}f", *values)))

    weight("token_embd.weight", (32, len(tokens)))
    weight("output_norm.weight", (32,), True)
    weight("output.weight", (32, len(tokens)))
    for layer in range(4):
        prefix = f"blk.{layer}."
        for name in ("attn_norm", "ffn_norm"):
            weight(prefix + name + ".weight", (32,), True)
        for name in ("attn_q", "attn_k", "attn_v", "attn_output"):
            weight(prefix + name + ".weight", (32, 32))
        for name in ("ffn_gate", "ffn_up"):
            weight(prefix + name + ".weight", (32, 64))
        weight(prefix + "ffn_down.weight", (64, 32))

    table, data = bytearray(), bytearray()
    for name, dims, payload in weights:
        table += string(name) + struct.pack("<I", len(dims))
        table += struct.pack(f"<{len(dims)}Q", *dims)
        table += struct.pack("<IQ", 0, len(data))
        data += pad(payload)
    header = b"GGUF" + struct.pack("<IQQ", 3, len(weights), len(kv)) + b"".join(kv) + table
    path.write_bytes(pad(header) + data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=pathlib.Path)
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    with tempfile.TemporaryDirectory() as directory:
        model = pathlib.Path(directory) / "tiny-llada.gguf"
        write_fixture(model)
        for decoder in ("confidence", "clad"):
            result = subprocess.run(
                [str(binary), "diffuse", str(model), "--prompt", "hello",
                 "--max-tokens", "8", "--steps", "8", "--block-length", "4",
                 "--decoder", decoder, "--threads", "2", "--json"],
                capture_output=True, text=True, timeout=90,
            )
            if result.returncode:
                raise RuntimeError(f"{decoder} failed: {result.stderr[-8192:]}")
            report = json.loads(result.stdout)
            assert report["phase"] == 6 and report["decoder"] == decoder
            assert report["generated_tokens"] == 8 and report["steps"] == 8
            assert report["input_tokens"] > 0 and report["shift_logits"] is False
            assert report["hardware_acceptance"] is False
            print(f"{decoder}: actual native diffusion graph produced all 8 positions")


if __name__ == "__main__":
    main()
