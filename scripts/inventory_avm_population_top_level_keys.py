"""Inventory source object key names without decoding any field values."""

from __future__ import annotations

import json
import mmap
from collections import Counter
from pathlib import Path

from data_v2_safe_loader import _decoded_string, _skip_value, _space


def top_level_key_counts(path: Path) -> Counter[str]:
    counts: Counter[str] = Counter()
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        pos = _space(data, 0)
        if data[pos] != ord("{"):
            raise ValueError("expected_root_object")
        pos = _space(data, pos + 1)
        records_found = False
        while data[pos] != ord("}"):
            key, pos = _decoded_string(data, pos)
            pos = _space(data, pos)
            if data[pos] != ord(":"):
                raise ValueError("expected_root_colon")
            pos = _space(data, pos + 1)
            if key != "records":
                pos = _skip_value(data, pos)
            else:
                if records_found or data[pos] != ord("["):
                    raise ValueError("records_array_missing_or_duplicated")
                records_found = True
                pos = _space(data, pos + 1)
                if data[pos] != ord("]"):
                    while True:
                        if data[pos] != ord("{"):
                            raise ValueError("expected_record_object")
                        pos = _space(data, pos + 1)
                        while data[pos] != ord("}"):
                            field, pos = _decoded_string(data, pos)
                            counts[field] += 1
                            pos = _space(data, pos)
                            if data[pos] != ord(":"):
                                raise ValueError("expected_record_colon")
                            pos = _skip_value(data, _space(data, pos + 1))
                            pos = _space(data, pos)
                            if data[pos] == ord("}"):
                                break
                            if data[pos] != ord(","):
                                raise ValueError("expected_record_separator")
                            pos = _space(data, pos + 1)
                        pos = _space(data, pos + 1)
                        if data[pos] == ord("]"):
                            break
                        if data[pos] != ord(","):
                            raise ValueError("expected_records_separator")
                        pos = _space(data, pos + 1)
                pos += 1
            pos = _space(data, pos)
            if data[pos] == ord("}"):
                break
            if data[pos] != ord(","):
                raise ValueError("expected_root_separator")
            pos = _space(data, pos + 1)
        if not records_found:
            raise ValueError("records_array_missing")
    return counts


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    print(json.dumps(dict(sorted(top_level_key_counts(args.source).items())), ensure_ascii=False, indent=2))
