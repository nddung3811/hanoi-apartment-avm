"""Count immediate child keys of one declared source object without values."""

from __future__ import annotations

import argparse
import json
import mmap
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_v2_safe_loader import _decoded_string, _skip_value, _space, index_records


def nested_key_counts(path: Path, parent_fields: set[str]) -> dict[str, Counter[str]]:
    counts_by_parent: dict[str, Counter[str]] = {field: Counter() for field in parent_fields}
    spans = index_records(path)
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for record in spans:
            pos = _space(data, record.start + 1)
            while data[pos] != ord("}"):
                key, pos = _decoded_string(data, pos)
                pos = _space(data, pos)
                if data[pos] != ord(":"):
                    raise ValueError("expected_record_colon")
                value_start = _space(data, pos + 1)
                if key in parent_fields and data[value_start] == ord("{"):
                    counts = counts_by_parent[key]
                    cursor = _space(data, value_start + 1)
                    while data[cursor] != ord("}"):
                        child, cursor = _decoded_string(data, cursor)
                        counts[child] += 1
                        cursor = _space(data, cursor)
                        if data[cursor] != ord(":"):
                            raise ValueError("expected_nested_colon")
                        cursor = _space(data, _skip_value(data, _space(data, cursor + 1)))
                        if data[cursor] == ord("}"):
                            break
                        if data[cursor] != ord(","):
                            raise ValueError("expected_nested_separator")
                        cursor = _space(data, cursor + 1)
                    pos = cursor + 1
                else:
                    pos = _skip_value(data, value_start)
                pos = _space(data, pos)
                if data[pos] == ord("}"):
                    break
                if data[pos] != ord(","):
                    raise ValueError("expected_record_separator")
                pos = _space(data, pos + 1)
    return counts_by_parent


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("parent_fields", nargs="+")
    args = parser.parse_args()
    result = nested_key_counts(args.source, set(args.parent_fields))
    print(json.dumps({parent: dict(sorted(counts.items())) for parent, counts in sorted(result.items())}, ensure_ascii=False, indent=2))
