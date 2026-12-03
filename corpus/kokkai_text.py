"""国会会議録（raw/kokkai/pages の API 応答）から、発言の本文だけを parquet（text 列）に書く（2026-11-26）。

かな漢字変換の話し言葉を足すために使う（experiments/20261126-kanji-new-text）。
- 決めた年（既定 2000 年）以降の会議だけ。昔の言い回しを避ける。
- 発言の頭の「○議長（某君）」と、〔賛成者起立〕などのト書き、罫線は消す。会議録情報（発言番号 0）は使わない。
  発言者の名前は本文に残さない（頭を消す）。本文の中の「某君」の文は、make_kanji_sft.py 側では外せないので、ここで行ごと落とす。
- 会議の issueID から決まる 2% を、学習に使わない検証用として別のフォルダに書く（--heldout）。

例: kokkai_text.py ~/ixv-lm-data/raw/kokkai/pages --out ~/ixv-lm-data/clean/kokkai-2000 \
      --heldout ~/ixv-lm-data/clean/kokkai-2000-heldout
"""
import argparse
import gzip
import json
import re
import zlib
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HEAD = re.compile(r"^○[^　\s]{1,40}?[　\s]")
STAGE = re.compile(r"〔[^〕]*〕|［[^］]*］")
RULE = re.compile(r"^[―－─━\-－　\s]+$")
NAME = re.compile(r"君[、。　）]|君$")


def clean(speech):
    speech = HEAD.sub("", speech.strip())
    lines = []
    for line in speech.replace("\r\n", "\n").split("\n"):
        line = STAGE.sub("", line).strip("　 \t")
        if not line or RULE.match(line) or NAME.search(line):
            continue
        lines.append(line)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pages", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--since", default="2000-01-01")
    parser.add_argument("--heldout-per-mille", type=int, default=20)
    parser.add_argument("--per-file", type=int, default=100000)
    args = parser.parse_args()

    buffers = {args.out: [], args.heldout: []}
    counts = {args.out: 0, args.heldout: 0}
    seen = set()

    def flush(dest, force=False):
        rows = buffers[dest]
        if rows and (force or len(rows) >= args.per_file):
            dest.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table({"text": rows}), dest / f"part-{counts[dest]:05d}.parquet")
            counts[dest] += 1
            buffers[dest] = []

    stats = {"meetings": 0, "speeches": 0}
    for path in sorted(args.pages.glob("*.json.gz")):
        for meeting in json.load(gzip.open(path))["meetingRecord"]:
            if meeting["date"] < args.since or meeting["issueID"] in seen:
                continue
            seen.add(meeting["issueID"])
            stats["meetings"] += 1
            held = zlib.crc32(meeting["issueID"].encode()) % 1000 < args.heldout_per_mille
            dest = args.heldout if held else args.out
            for speech in meeting["speechRecord"]:
                if speech["speechOrder"] == "0" or not speech["speech"]:
                    continue
                text = clean(speech["speech"])
                if len(text) >= 20:
                    buffers[dest].append(text)
                    stats["speeches"] += 1
            flush(dest)
    for dest in buffers:
        flush(dest, force=True)
    print(json.dumps({**stats, "train_files": counts[args.out], "heldout_files": counts[args.heldout]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
