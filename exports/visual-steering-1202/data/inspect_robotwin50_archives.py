"""Read public HF file metadata only; do not download demonstration archives."""
import argparse
import json
from pathlib import Path
from urllib.request import urlopen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    revision = "9dc9299c163db059931898a9f0852098a61155a1"
    url = f"https://huggingface.co/api/datasets/TianxingChen/RoboTwin2.0/tree/{revision}/dataset?recursive=true&expand=false&limit=1000"
    rows = []
    while url:
        with urlopen(url, timeout=45) as response:
            rows.extend(json.load(response))
            link = response.headers.get("Link", "")
        url = next((part.split("<", 1)[1].split(">", 1)[0] for part in link.split(",") if 'rel="next"' in part), None)
    archives = [row for row in rows if row["path"].endswith("/aloha-agilex_clean_50.zip")]
    result = {"repo_id": "TianxingChen/RoboTwin2.0", "revision": revision,
              "verified_at": "2026-12-03", "archive_count": len(archives),
              "total_bytes": sum(row.get("size", 0) for row in archives),
              "archives": [{"task": row["path"].split("/")[1], "path": row["path"],
                            "bytes": row.get("size"), "lfs": row.get("lfs")} for row in archives]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "archives"}))


if __name__ == "__main__":
    main()
