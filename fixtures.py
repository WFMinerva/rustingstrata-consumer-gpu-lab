"""Deterministic fictional inventory, no private inputs. Python >= 3.10."""

import json
import sys

SIZES = [
    (1260, 3396),
    (2530, 9124),
    (3790, 2337),
    (4110, 6713),
    (4430, 7891),
    (4740, 5214),
    (4900, 4879),
]


def question(text):
    return dict(
        messages=[dict(role="user", content=text)],
        max_tokens=2048,
        reasoning_effort="low",
        stream=True,
        model="heretic-35b-local",
        seed=42,
    )


def inventory(n, seed):
    def code(j):
        return f"Q{(8923 * j + seed) % 100000:05d}"

    text = f"资料{seed}。以下为虚构库存清单。\n" + "".join(
        f"第{j:04d}项 仓库{(j + 3) % 19:02d} 蓝图编号 {code(j)} 数量{(j * 17 + 3) % 83}件。\n"
        for j in range(1, n + 1)
    )
    indices = [19, n // 2, n - 11]
    text += f"请依次读取第{indices[0]}、{indices[1]}、{indices[2]}项，给出这三项的蓝图编号。仅输出三个编号，用逗号分隔。"
    return dict(name=f"n{n}", expected=[code(j) for j in indices]), question(text)


def curve():
    return [
        (
            dict(name="warm", expected=["中国"]),
            question("请仅回答北京是哪个国家的首都。"),
        )
    ] + [inventory(*v) for v in SIZES]


if __name__ == "__main__":
    for key, body in curve():
        print(json.dumps(key if "--answers" in sys.argv else body, ensure_ascii=False))
