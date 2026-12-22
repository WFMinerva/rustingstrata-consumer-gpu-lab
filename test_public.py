"""Offline regression tests. Requires only the Python standard library."""

import base64
import hashlib
import re
import struct
import unittest
import zlib

from fixtures import curve
from power import integrate
from workloads import DIGITS, make, score


def decode(blob):
    """Independently read the writer's RGB PNG subset, including every CRC."""
    assert blob[:8] == bytes.fromhex("89504e470d0a1a0a")
    blocks = {}
    pos = 8
    while pos < len(blob):
        n, kind = struct.unpack_from(">I4s", blob, pos)
        block = blob[pos + 8 : pos + 8 + n]
        assert struct.unpack_from(">I", blob, pos + 8 + n)[0] == zlib.crc32(
            kind + block
        )
        blocks[kind] = block
        pos += 12 + n
    assert list(blocks) == [b"IHDR", b"IDAT", b"IEND"]
    w, h = struct.unpack_from(">II", blocks[b"IHDR"])
    raw = zlib.decompress(blocks[b"IDAT"])
    assert len(raw) == h * (3 * w + 1) and not any(raw[:: 3 * w + 1])

    def pixel(x, y):
        i = y * (3 * w + 1) + 1 + x * 3
        return raw[i : i + 3].hex()

    return w, h, pixel


class TestCorpus(unittest.TestCase):
    def test_ordinal(self):
        from workloads import ordinal_score

        tag = dict(task="locate", name="sample", expected=[3, 4])
        self.assertFalse(score(tag, "第三行,第四列", "stop", 6))
        self.assertTrue(ordinal_score(tag, "第三行,第四列", "stop", 6))
        self.assertFalse(ordinal_score(tag, "第四行,第三列", "stop", 6))
        self.assertFalse(ordinal_score(tag, "第三行,第四列", "length", 6))

    def test_inventory(self):
        for tag, req in curve()[1:]:
            raw = req["messages"][0]["content"].splitlines()
            codes = [re.search("Q[0-9]{5}", r)[0] for r in raw[1:-1]]
            self.assertEqual(len(set(codes)), len(codes))
            indexes = [int(x) for x in re.findall(r"\d+", raw[-1])]
            self.assertEqual([codes[x - 1] for x in indexes], tag["expected"])
            txt = ",".join(tag["expected"])
            self.assertTrue(score(tag, txt, "stop", 10))
            self.assertFalse(score(tag, txt, "length", 10))
            self.assertFalse(score(tag, txt + txt, "stop", 10))
            self.assertFalse(
                score(tag, ",".join(reversed(tag["expected"])), "stop", 10)
            )

    def test_images(self):
        images = set()
        counts = {}
        for part in range(4):
            block = make("grid" + str(part))
            self.assertEqual(len(block), 29)
            for tag, req in block[1:]:
                uri = req["messages"][0]["content"][0]["image_url"]["url"]
                blob = base64.b64decode(uri.split(",")[1], validate=True)
                self.assertEqual(hashlib.sha256(blob).hexdigest(), tag["image"])
                images.add(tag["image"])
                w, h, pixel = decode(blob)
                rows, cols = tag["shape"]
                self.assertEqual((rows * 128, cols * 128), (h, w))
                k = (rows, cols, tag["task"])
                counts[k] = counts.get(k, 0) + 1
                if tag["task"] == "locate":
                    cells = [
                        [y + 1, x + 1]
                        for y in range(rows)
                        for x in range(cols)
                        if pixel(x * 128 + 64, y * 128 + 64) == "f04e12"
                    ]
                    self.assertEqual(cells, [tag["expected"]])
                else:
                    y, x = map(int, re.findall(r"第(\d+)", tag["question"]))
                    observed = ""
                    for start in (24, 72):
                        pattern = " ".join(
                            "".join(
                                "1"
                                if pixel(
                                    (x - 1) * 128 + start + 8 * c,
                                    (y - 1) * 128 + 40 + 8 * r,
                                )
                                == "132537"
                                else "0"
                                for c in range(5)
                            )
                            for r in range(7)
                        )
                        observed += str(DIGITS.index(pattern))
                    self.assertEqual([int(observed)], tag["expected"])
                txt = ",".join(map(str, tag["expected"]))
                self.assertTrue(score(tag, txt, "stop", 1))
                self.assertFalse(score(tag, txt + ",0", "stop", 1))
                self.assertFalse(score(tag, txt, "length", 1))
        self.assertEqual(
            (len(images), len(counts), set(counts.values())), (112, 8, {14})
        )

    def test_cache(self):
        clean = make("cache0")
        interleaved = make("cache1")
        self.assertEqual(len(interleaved), 13)
        self.assertEqual(
            clean, [(t, r) for t, r in interleaved if not t["name"].startswith("title")]
        )
        for (t, r), (nt, nr) in zip(clean[1:], clean[2:]):
            self.assertEqual(r["messages"], nr["messages"][:-2])
            self.assertEqual(t["expected"], [nr["messages"][-2]["content"]])

    def test_power(self):
        self.assertEqual(
            integrate([[0, 0, 1], [1, 2, 1]], 0.25, 0.75), ([0.5 / 3600, 0.5 / 3600], 1)
        )
        with self.assertRaises(ValueError):
            integrate([[0, 5, 5], [2, 5, 5]], 0.5, 1.5)


if __name__ == "__main__":
    unittest.main()
