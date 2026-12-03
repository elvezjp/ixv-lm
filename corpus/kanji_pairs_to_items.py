"""make_kanji_sft.py の対（jsonl）を、AJIMEE-Bench と同じ形の採点用の問題（json）にする（2026-11-26）。

学習に使わない文書（国会会議録の 2%、FineWeb2 の 1 ファイル）から作った対を、学習と重ならない検証の文にする。
train/eval_kanji.py と ime/eval_engine.py の --items にそのまま渡せる。答えは元の文の 1 通りだけ。

例: kanji_pairs_to_items.py a.jsonl b.jsonl --out ~/ixv-lm-data/eval/heldout/kanji-heldout-v1.json
"""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pairs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    items = []
    for path in args.pairs:
        for line in path.open():
            row = json.loads(line)
            user, answer = row["messages"][0]["content"], row["messages"][1]["content"]
            context, kana = user.removeprefix("前：").split("\n読み：")
            items.append({"index": str(len(items)), "source": row["source"], "context_text": context, "input": kana,
                          "expected_output": [answer], "original_text": context + answer})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(items, ensure_ascii=False, indent=1))
    print(json.dumps({"out": str(args.out), "items": len(items)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
