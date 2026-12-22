"""One-slot prefix retention. Static synthetic history, never real replies."""

from fixtures import inventory, question


def series(interrupt):
    tag, base = inventory(1260, 3396)
    body = base["messages"][0]["content"]
    records = body.split("请依次读取")[0]
    lookup = {i: f"Q{(8923 * i + 3396) % 100000:05d}" for i in range(1, 1261)}
    history = [{"role": "user", "content": records + "请仅返回第19项的蓝图编号。"}]
    for i, n in enumerate((19, 507, 24, 1219, 892, 517, 1141, 673, 59)):
        if i in (2, 5, 8):
            if interrupt:
                yield (
                    {"name": f"title{i}", "expected": ["Q29001"]},
                    question(
                        "为一段虚构库存清单对话生成简短标题。标题只允许写Q29001。"
                    ),
                )
        if i:
            history.append(dict(role="user", content=f"请仅返回第{n}项的蓝图编号。"))
        yield (
            {"name": f"turn{i}", "expected": [lookup[n]]},
            dict(base, messages=history.copy()),
        )
        history.append(dict(role="assistant", content=lookup[n]))
