from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

JOINTS = ("torso", "neck", "right_shoulder", "left_shoulder", "left_elbow", "right_elbow")


def convert(data: dict) -> str:
    lines = [f"calibrated = {'true' if data.get('system_calibrated') else 'false'}"]
    for name in JOINTS:
        j = data.get(name)
        if not isinstance(j, dict):
            raise SystemExit(f"missing joint {name}")
        center = j.get("center", (j["min"] + j["max"]) // 2)
        lines += [
            "",
            f"[joints.{name}]",
            f"channel = {int(j['channel'])}",
            f"min = {int(j['min'])}",
            f"center = {int(center)}",
            f"max = {int(j['max'])}",
        ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="motorData_calibrated.json → config/robot.toml")
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=Path("config/robot.toml"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.out.exists() and not args.force:
        print(f"{args.out} exists; pass --force to overwrite", file=sys.stderr)
        return 1
    text = convert(json.loads(args.source.read_text(encoding="utf-8")))
    args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
