#!/usr/bin/env python3
"""Exercise the compiled native splitter with generated GGUF v3 fixtures."""
import argparse
import pathlib
import struct
import subprocess
import tempfile
import unittest

BINARY = None


def string(value):
    value = value.encode()
    return struct.pack('<Q', len(value)) + value


def pad(value, alignment):
    return value + bytes((-len(value)) % alignment)


def fixture(path, alignment, tensors):
    header = b'GGUF' + struct.pack('<IQQ', 3, len(tensors), 1)
    header += string('general.alignment') + struct.pack('<II', 4, alignment)
    data = b''
    for name, payload in tensors:
        header += string(name) + struct.pack('<IQIQ', 1, len(payload) // 4, 0, len(data))
        data += pad(payload, alignment)
    path.write_bytes(pad(header, alignment) + data)


def read_fixture(path):
    with path.open('rb') as f:
        def take(fmt):
            size = struct.calcsize(fmt)
            return struct.unpack(fmt, f.read(size))

        def name():
            return f.read(take('<Q')[0]).decode()

        assert f.read(4) == b'GGUF'
        version, count, metadata = take('<IQQ')
        assert version == 3
        kv = {}
        for _ in range(metadata):
            key = name()
            code, = take('<I')
            kv[key] = take({2: '<H', 4: '<I', 5: '<i'}[code])[0]
        entries = []
        for _ in range(count):
            key = name()
            ndim, = take('<I')
            assert ndim == 1
            length, dtype, offset = take('<QIQ')
            assert dtype == 0
            entries.append((key, length * 4, offset))
        alignment = kv.get('general.alignment', 32)
        start = (f.tell() + alignment - 1) // alignment * alignment
        data = {}
        for key, length, offset in entries:
            assert offset % alignment == 0
            f.seek(start + offset)
            payload = f.read(length)
            assert len(payload) == length
            data[key] = payload
    return alignment, data


class NativeSplitTests(unittest.TestCase):
    def setUp(self):
        if BINARY is None:
            self.skipTest('run with the compiled llama-gguf-split path')
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = pathlib.Path(self.directory.name)
        self.source = self.root / 'source.gguf'
        self.tensors = [('a', bytes(range(256)) * 5000), ('b', b'abcd' * 13), ('c', b'efgh' * 4)]

    def run_splitter(self, *args, success=True):
        proc = subprocess.run([str(BINARY), *map(str, args)], capture_output=True, timeout=30)
        if success:
            self.assertEqual(proc.returncode, 0, proc.stderr.decode(errors='replace'))
        else:
            self.assertNotEqual(proc.returncode, 0)
        return proc

    def split(self, alignment=128):
        fixture(self.source, alignment, self.tensors)
        self.run_splitter('--split-max-tensors', 1, self.source, self.root / 'part')
        parts = sorted(self.root.glob('part-*.gguf'))
        self.assertEqual(len(parts), 3)
        return parts

    def test_roundtrip_default_and_custom_alignment(self):
        for alignment in (32, 128):
            with self.subTest(alignment=alignment):
                parts = self.split(alignment)
                for part, tensor in zip(parts, self.tensors):
                    self.assertEqual(read_fixture(part), (alignment, dict([tensor])))
                merged = self.root / f'merged-{alignment}.gguf'
                self.run_splitter('--merge', parts[0], merged)
                self.assertEqual(read_fixture(merged), (alignment, dict(self.tensors)))
                for part in parts:
                    part.unlink()

    def test_truncated_source_is_rejected(self):
        fixture(self.source, 128, self.tensors)
        content = self.source.read_bytes()
        self.source.write_bytes(content[:-256])
        self.run_splitter('--split-max-tensors', 1, self.source, self.root / 'part', success=False)

    def test_truncated_shard_is_rejected_even_dry_run(self):
        parts = self.split()
        content = parts[0].read_bytes()
        parts[0].write_bytes(content[:-256])
        self.run_splitter('--merge', '--dry-run', parts[0], self.root / 'merged.gguf', success=False)

    def test_wrong_shard_identity_is_rejected(self):
        parts = self.split()
        parts[1].write_bytes(parts[2].read_bytes())
        self.run_splitter('--merge', parts[0], self.root / 'merged.gguf', success=False)
        self.assertFalse((self.root / 'merged.gguf').exists())

    def test_duplicate_tensor_across_shards_is_rejected(self):
        parts = self.split()
        raw = bytearray(parts[1].read_bytes())
        key = string('b') + struct.pack('<IQIQ', 1, len(self.tensors[1][1]) // 4, 0, 0)
        start = raw.index(key)
        raw[start + 8] = ord('a')
        parts[1].write_bytes(raw)
        self.run_splitter('--merge', parts[0], self.root / 'merged.gguf', success=False)
        self.assertFalse((self.root / 'merged.gguf').exists())

    def test_inconsistent_total_is_rejected(self):
        parts = self.split()
        raw = bytearray(parts[1].read_bytes())
        key = string('split.tensors.count')
        start = raw.index(key) + len(key)
        self.assertEqual(struct.unpack_from('<I', raw, start)[0], 5)
        struct.pack_into('<i', raw, start + 4, 99)
        parts[1].write_bytes(raw)
        self.run_splitter('--merge', parts[0], self.root / 'merged.gguf', success=False)
        self.assertFalse((self.root / 'merged.gguf').exists())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('binary', type=pathlib.Path)
    args = parser.parse_args()
    BINARY = args.binary.resolve(strict=True)
    unittest.main(argv=[__file__], verbosity=2)
