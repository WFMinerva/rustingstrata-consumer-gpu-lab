"""Public synthetic workloads and grading. No file inputs, fonts or downloads."""

import base64
import hashlib
import random
import re
import struct
import zlib

from fixtures import curve, question

DIGITS = (
    "01110 10001 10001 10001 10001 10001 01110",
    "00100 01100 00100 00100 00100 00100 01110",
    "01110 10001 00001 00010 00100 01000 11111",
    "11110 00001 00001 01110 00001 00001 11110",
    "00010 00110 01010 10010 11111 00010 00010",
    "11111 10000 10000 11110 00001 00001 11110",
    "01110 10000 10000 11110 10001 10001 01110",
    "11111 00001 00010 00010 00100 01000 01000",
    "01110 10001 10001 01110 10001 10001 01110",
    "01110 10001 10001 01111 00001 00001 01110",
)


def png(rows, cols, target, numbers):
    """RGB, 128px per cell. Fixed hand-defined digits avoid platform font differences."""
    width, height = cols * 128, rows * 128
    lines = [bytearray(b"\xff" * (width * 3)) for _ in range(height)]

    def block(x, y, w, h, color):
        line = bytes.fromhex(color) * w
        for j in range(y, y + h):
            lines[j][x * 3 : (x + w) * 3] = line

    for cell in range(cols * rows):
        y, x = divmod(cell, cols)
        left, top = x * 128, y * 128
        color = "E3EDF8" if numbers else ("F04E12" if cell == target else "2468AD")
        block(left + 6, top + 6, 116, 116, color)
        if numbers:
            for i, char in enumerate(str(numbers[cell])):
                for r, bits in enumerate(DIGITS[int(char)].split()):
                    for c, bit in enumerate(bits):
                        if bit == "1":
                            block(
                                left + 20 + 48 * i + 8 * c,
                                top + 36 + 8 * r,
                                8,
                                8,
                                "132537",
                            )

    def pack(*args):
        return struct.pack(">" + len(args) * "I", *args)

    def chunk(name, data):
        return pack(len(data)) + name + data + pack(zlib.crc32(name + data))

    rgb = b"".join(b"\0" + line for line in lines)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", pack(width, height) + bytes([8, 2, 0, 0, 0]))
        + chunk(b"IDAT", zlib.compress(rgb, 6))
        + chunk(b"IEND", b"")
    )


def warm(cap):
    tag, req = curve()[0]
    return tag, dict(req, max_tokens=cap)


def grid(part):
    """Four blocks of 28; each layout has 14 independent tasks of each type."""
    if part not in range(4):
        raise ValueError("part")
    rng = random.Random(2212881)
    blocks = [[] for _ in range(4)]
    for h, w in [(4, 4), (4, 7), (7, 4), (7, 7)]:
        for task in ("locate", "code"):
            for j, cell in enumerate(rng.sample(range(h * w), 14)):
                r, c = divmod(cell, w)
                y, x = r + 1, c + 1
                nums = rng.sample(range(10, 100), h * w) if task == "code" else None
                img = png(h, w, cell, nums)
                prompt = (
                    f"请读出图中从上往下第{y}行、从左往右第{x}列的两位数。都从1开始。只写那个两位数。"
                    if nums
                    else "图里有一个橙红色方块，其余是蓝色。它在第几行、第几列？从上到下数行，从左到右数列，都从1开始。仅写行号和列号，中间用逗号分开。"
                )
                uri = "data:image/png;base64," + base64.b64encode(img).decode()
                req = question(
                    [
                        dict(type="image_url", image_url=dict(url=uri)),
                        dict(type="text", text=prompt),
                    ]
                )
                req["max_tokens"] = 1024
                tag = dict(
                    name=f"{task}_{h}x{w}_{j:02}",
                    task=task,
                    shape=[h, w],
                    position=[y, x],
                    expected=[nums[cell]] if nums else [y, x],
                    numbers=nums,
                    image=hashlib.sha256(img).hexdigest(),
                    question=prompt,
                )
                offset = (2 * int(h == 7) + int(w == 7) + int(bool(nums))) % 4
                blocks[(j + offset) % 4].append((tag, req))
    rng.shuffle(blocks[part])
    return [warm(1024)] + blocks[part]


def fixed():
    result = [warm(512)]
    for i, title in enumerate(
        ["海上的图书馆", "山里的邮递员", "小镇五十年", "潮汐和花园"]
    ):
        req = question(
            f"请以《{title}》为题创作一篇完整的中文小说，约三千字。请描写季节变化，使用节制的语言，细写人物对话和环境变化。直接给正文。"
        )
        result.append((dict(name=f"text{i}"), dict(req, max_tokens=512)))
    memo = "下面是虚构的创作素材，请按用户指示改写成小说。\n" + "".join(
        f"第{j:03d}天，写信人走过第{(j * 17) % 83}号路口，听到第{(j + 1) % 8}班车驶过的声音，想起海风。\n"
        for j in range(1, 132)
    )
    for i, role in enumerate(["写信人的邻居", "车站的值班员"]):
        req = question(
            f"请以{role}为第一人称，基于素材写一篇三千字以上的中文小说，不要复述表格。请细写人物关系，叙述每周的变化。直接给正文。"
        )
        req["messages"].insert(0, dict(role="system", content=memo))
        result.append((dict(name=f"prefix{i}"), dict(req, max_tokens=512)))
    return result


def make(name):
    if name == "parity":
        from fixtures import inventory

        a = [warm(512)]
        for n, seed in [(230, 7135), (590, 3103), (1260, 3396)]:
            t, r = inventory(n, seed)
            a.append((t, dict(r, max_tokens=512)))
        return a
    if name in ("cache0", "cache1"):
        from cache_probe import series

        return [warm(2048)] + list(series(name == "cache1"))
    if name == "curve":
        return curve()
    if name == "fixed":
        return fixed()
    if name.startswith("grid"):
        return grid(int(name[-1]))
    if name in ("stock", "turbo", "split"):
        a = curve()
        return [a[0], a[1], a[4], a[-1]]
    raise ValueError(name)


def score(tag, text, finish, tokens):
    if tag["name"] == "warm":
        return "中国" in text and finish == "stop"
    if "expected" not in tag:
        return tokens == 512  # completion of fixed-length workload only
    if tag.get("task") in ("locate", "code"):
        observed = [int(n) for n in re.findall(r"\d+", text)]
    else:
        observed = re.findall(r"Q\d{5}", text)
    return observed == tag["expected"] and finish == "stop"


def ordinal_score(tag, text, finish, tokens):
    """Post-hoc sensitivity check for Chinese row and column ordinals."""
    cn = re.fullmatch(
        r"第([一二三四五六七])行[,，]第([一二三四五六七])列", text.strip()
    )
    if cn and tag.get("task") == "locate":
        return (
            finish == "stop"
            and [1 + "一二三四五六七".index(x) for x in cn.groups()] == tag["expected"]
        )
    return score(tag, text, finish, tokens)
