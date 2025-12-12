#!/usr/bin/env python3
"""
Check SRframe launcher batch status.

Usage:
  python scripts/check_launcher_batch.py --batch 20251212_075342

It parses saved/launchers/*_<BATCH>.out to find the run save_dir line and then
reports whether results.yaml exists.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
from dataclasses import dataclass


@dataclass
class RunStatus:
    tag: str
    out_path: str
    err_path: str
    save_dir: str | None
    has_results: bool
    err_nonempty: bool


SAVE_DIR_RE = re.compile(r"保存目录:\s*(.+)$")


def parse_save_dir(out_text: str) -> str | None:
    for line in out_text.splitlines():
        m = SAVE_DIR_RE.search(line.strip())
        if m:
            return m.group(1).strip()
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True, help="batch timestamp suffix, e.g. 20251212_075342")
    args = ap.parse_args()

    outs = sorted(glob.glob(f"saved/launchers/*_{args.batch}.out"))
    if not outs:
        raise SystemExit(f"No launcher logs found for batch={args.batch}")

    statuses: list[RunStatus] = []
    for out_path in outs:
        tag = os.path.basename(out_path).removesuffix(".out")
        err_path = out_path.removesuffix(".out") + ".err"
        out_text = open(out_path, "r", encoding="utf-8", errors="ignore").read()
        save_dir = parse_save_dir(out_text)
        has_results = bool(save_dir) and os.path.exists(os.path.join(save_dir, "results.yaml"))
        err_nonempty = os.path.exists(err_path) and os.path.getsize(err_path) > 0
        statuses.append(
            RunStatus(
                tag=tag,
                out_path=out_path,
                err_path=err_path,
                save_dir=save_dir,
                has_results=has_results,
                err_nonempty=err_nonempty,
            )
        )

    done = [s for s in statuses if s.has_results]
    pending = [s for s in statuses if not s.has_results]

    print(f"Batch {args.batch}: {len(done)}/{len(statuses)} done")

    if pending:
        print("\nPending:")
        for s in pending:
            sd = s.save_dir or "(save_dir not found yet)"
            err_flag = " ERR" if s.err_nonempty else ""
            print(f"- {s.tag}{err_flag}: {sd}")

    if done:
        print("\nDone:")
        for s in done:
            print(f"- {s.tag}: {s.save_dir}")


if __name__ == "__main__":
    main()


