"""Build mentor-facing market EDA from the frozen Batdongsan national dataset.

Only structured fields from the pinned modeling dataset are read. The charts
describe asking prices, not completed transaction prices.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = (
    ROOT
    / "data/processed/national_avm/"
    / "batdongsan-national-avm-v1.6-c51cff8f7c82/modeling_dataset.json"
)
OUTPUT_DIR = ROOT / "reports/mentor_20260928"
EXPECTED_ROWS = 10_534
MIN_CITY_N = 30
CLIP_LOW_Q = 0.01
CLIP_HIGH_Q = 0.99

STATUS_ORDER = ("clean", "proxy", "quarantine", "other_or_missing")
STATUS_LABELS = {
    "clean": "Clean — đạt bộ lọc",
    "proxy": "Proxy — cần xem thêm",
    "quarantine": "Quarantine — tạm cách ly",
    "other_or_missing": "Khác / chưa rõ",
}
STATUS_COLORS = {
    "clean": "#2f855a",
    "proxy": "#e49b32",
    "quarantine": "#b84a4a",
    "other_or_missing": "#8a8f98",
}
CITY_LABELS = {
    "Ba Ria Vung Tau": "Bà Rịa - Vũng Tàu",
    "Bac Giang": "Bắc Giang",
    "Bac Ninh": "Bắc Ninh",
    "Binh Dinh": "Bình Định",
    "Binh Duong": "Bình Dương",
    "Binh Thuan": "Bình Thuận",
    "Can Tho": "Cần Thơ",
    "Da Nang": "Đà Nẵng",
    "Dak Lak": "Đắk Lắk",
    "Dong Nai": "Đồng Nai",
    "Ha Nam": "Hà Nam",
    "Ha Tinh": "Hà Tĩnh",
    "Hai Duong": "Hải Dương",
    "Hai Phong": "Hải Phòng",
    "Hanoi": "Hà Nội",
    "Hau Giang": "Hậu Giang",
    "Ho Chi Minh City": "TP. Hồ Chí Minh",
    "Hung Yen": "Hưng Yên",
    "Khanh Hoa": "Khánh Hòa",
    "Kien Giang": "Kiên Giang",
    "Lam Dong": "Lâm Đồng",
    "Lao Cai": "Lào Cai",
    "Long An": "Long An",
    "Nam Dinh": "Nam Định",
    "Nghe An": "Nghệ An",
    "Ninh Binh": "Ninh Bình",
    "Ninh Thuan": "Ninh Thuận",
    "Phu Tho": "Phú Thọ",
    "Phu Yen": "Phú Yên",
    "Quang Binh": "Quảng Bình",
    "Quang Nam": "Quảng Nam",
    "Quang Ninh": "Quảng Ninh",
    "Tay Ninh": "Tây Ninh",
    "Thai Binh": "Thái Bình",
    "Thai Nguyen": "Thái Nguyên",
    "Thanh Hoa": "Thanh Hóa",
    "Thua Thien Hue": "Thừa Thiên Huế",
    "Tien Giang": "Tiền Giang",
    "Vinh Phuc": "Vĩnh Phúc",
}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.unicode_minus": False,
        "font.size": 9,
        "axes.titlesize": 12,
        "axes.labelsize": 9,
    }
)


def _valid_positive_number(value: object) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result) or result <= 0:
        return None
    return result


def _city(row: dict[str, Any]) -> str:
    value = str(row.get("city") or "").strip()
    return value or "Không rõ"


def _city_label(city: str) -> str:
    return CITY_LABELS.get(city, city)


def _vietnamese_integer(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def _vietnamese_decimal(value: float, digits: int = 2) -> str:
    value_text = f"{value:,.{digits}f}"
    return value_text.replace(",", "_").replace(".", ",").replace("_", ".")


def _quantile(values: list[float], q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=float), q))


def _distribution_summary(
    values: list[float],
    *,
    clean_rows: int,
    unit: str,
    display_factor: float,
    display_unit: str,
) -> dict[str, Any]:
    if not values:
        raise ValueError(f"No valid positive Clean values for {unit}")
    lower = _quantile(values, CLIP_LOW_Q)
    upper = _quantile(values, CLIP_HIGH_Q)
    outside_n = sum(value < lower or value > upper for value in values)
    return {
        "unit": unit,
        "display_unit": display_unit,
        "display_factor_from_unit": display_factor,
        "n": len(values),
        "n_clean_rows": clean_rows,
        "n_missing_invalid_or_nonpositive": clean_rows - len(values),
        "median": float(np.median(values)),
        "p5": _quantile(values, 0.05),
        "p95": _quantile(values, 0.95),
        "visual_clip": {
            "rule": "P1–P99 of valid Clean values; clipping is for the chart only",
            "p1": lower,
            "p99": upper,
            "outside_n": outside_n,
            "outside_pct_of_valid_n": 100.0 * outside_n / len(values),
        },
    }


def _save_city_quality_chart(
    city_quality: dict[str, Counter[str]], output_path: Path
) -> None:
    cities = sorted(city_quality, key=lambda city: sum(city_quality[city].values()))
    totals = [sum(city_quality[city].values()) for city in cities]
    y = np.arange(len(cities))
    fig_height = max(9.5, 0.34 * len(cities))
    fig, ax = plt.subplots(figsize=(12.5, fig_height))
    left = np.zeros(len(cities), dtype=float)

    for status in STATUS_ORDER:
        values = np.asarray(
            [city_quality[city].get(status, 0) for city in cities], dtype=float
        )
        ax.barh(
            y,
            values,
            left=left,
            color=STATUS_COLORS[status],
            edgecolor="white",
            linewidth=0.25,
            label=STATUS_LABELS[status],
        )
        left += values

    for row_index, total in enumerate(totals):
        ax.text(
            total + max(totals) * 0.006,
            row_index,
            _vietnamese_integer(total),
            va="center",
            ha="left",
            fontsize=7.5,
            color="#30343b",
        )

    ax.set_yticks(y, [_city_label(city) for city in cities])
    ax.set_xlabel("Số lần quan sát tin rao")
    ax.set_title("Số lần quan sát theo tỉnh/thành và trạng thái chất lượng")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    ax.set_xlim(0, max(totals) * 1.14)
    fig.text(
        0.01,
        0.005,
        "Trạng thái cuối lấy từ avm_eligibility; "
        "số ở cuối mỗi thanh là tổng theo tỉnh/thành.",
        ha="left",
        fontsize=8,
        color="#4b5563",
    )
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _save_top_city_chart(
    city_counts: Counter[str],
    total_rows: int,
    output_path: Path,
) -> list[dict[str, Any]]:
    top_cities = sorted(
        city_counts.items(), key=lambda item: (-item[1], item[0].casefold())
    )[:7]
    other_rows = total_rows - sum(count for _, count in top_cities)
    other_city_count = len(city_counts) - len(top_cities)
    chart_rows = [
        {
            "city": city,
            "city_label_vi": _city_label(city),
            "n": count,
        }
        for city, count in top_cities
    ]
    chart_rows.append(
        {
            "city": None,
            "city_label_vi": f"Khác ({other_city_count} tỉnh/thành)",
            "n": other_rows,
        }
    )

    labels = [row["city_label_vi"] for row in chart_rows]
    values = [row["n"] for row in chart_rows]
    y = np.arange(len(chart_rows))
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    bars = ax.barh(y, values, color="#367da8", height=0.66)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Số dòng dữ liệu")
    ax.set_title("Phân bố dữ liệu đã thu thập theo địa bàn")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    pad = max(values) * 0.012
    for bar, value in zip(bars, values, strict=True):
        ax.text(
            value + pad,
            bar.get_y() + bar.get_height() / 2,
            _vietnamese_integer(value),
            va="center",
            ha="left",
            fontsize=9,
        )
    ax.set_xlim(0, max(values) * 1.16)
    fig.text(
        0.01,
        0.015,
        f"{_vietnamese_integer(total_rows)} dòng dữ liệu · chốt 25/09/2026 · "
        f"Nhóm Khác gộp {other_city_count} tỉnh/thành còn lại.",
        ha="left",
        fontsize=9,
        color="#4b5563",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return chart_rows


def _save_clean_distributions(
    price_values: list[float],
    area_values: list[float],
    price_stats: dict[str, Any],
    area_stats: dict[str, Any],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.3))

    for ax, values, stats, title, factor, x_label in (
        (
            axes[0],
            price_values,
            price_stats,
            "Giá rao",
            1_000_000_000,
            "Giá rao (tỷ đồng)",
        ),
        (axes[1], area_values, area_stats, "Diện tích", 1.0, "Diện tích (m²)"),
    ):
        clip = stats["visual_clip"]
        low = clip["p1"] / factor
        high = clip["p99"] / factor
        shown = [
            value / factor for value in values if clip["p1"] <= value <= clip["p99"]
        ]
        ax.hist(
            shown,
            bins=40,
            color="#367da8",
            edgecolor="white",
            linewidth=0.35,
        )
        ax.axvline(
            stats["median"] / factor,
            color="#bc4b51",
            linestyle="--",
            linewidth=1.5,
            label=f"Trung vị: {_vietnamese_decimal(stats['median'] / factor)}",
        )
        ax.set_xlim(low, high)
        ax.set_title(title)
        ax.set_xlabel(x_label)
        ax.set_ylabel("Số lần quan sát")
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.legend(loc="upper right", frameon=False)
        note = (
            f"n = {_vietnamese_integer(stats['n'])}\n"
            f"Trung vị: {_vietnamese_decimal(stats['median'] / factor)}\n"
            f"P5–P95: {_vietnamese_decimal(stats['p5'] / factor)}–"
            f"{_vietnamese_decimal(stats['p95'] / factor)}\n"
            f"Ngoài khoảng vẽ P1–P99: "
            f"{_vietnamese_decimal(clip['outside_pct_of_valid_n'], 1)}% "
            f"({_vietnamese_integer(clip['outside_n'])})"
        )
        ax.text(
            0.02,
            0.97,
            note,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.9},
        )

    fig.suptitle(
        "Phân bố giá rao và diện tích trên nhóm đã kiểm tra chặt — "
        f"{_vietnamese_integer(price_stats['n'])} dòng",
        fontsize=13,
    )
    fig.text(
        0.01,
        0.005,
        "Hình ẩn khoảng 1% thấp nhất và cao nhất ở mỗi đầu trục; thống kê dùng toàn bộ "
        "giá trị hợp lệ. Giá là giá rao, không phải giá giao dịch.",
        ha="left",
        fontsize=8,
        color="#4b5563",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _city_price_per_m2(
    clean_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_city: dict[str, list[float]] = defaultdict(list)
    for row in clean_rows:
        price = _valid_positive_number(row.get("asking_price_vnd"))
        area = _valid_positive_number(row.get("area_m2"))
        if price is not None and area is not None:
            by_city[_city(row)].append(price / area)

    included: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for city, values in by_city.items():
        n = len(values)
        record = {
            "city": city,
            "city_label_vi": _city_label(city),
            "n": n,
            "median_vnd_per_m2": float(np.median(values)),
            "p5_vnd_per_m2": _quantile(values, 0.05),
            "p95_vnd_per_m2": _quantile(values, 0.95),
        }
        (included if n >= MIN_CITY_N else excluded).append(record)

    included.sort(key=lambda row: row["median_vnd_per_m2"])
    excluded.sort(key=lambda row: row["n"], reverse=True)
    return included, excluded


def _save_city_price_per_m2_chart(
    included: list[dict[str, Any]], output_path: Path
) -> None:
    if not included:
        raise ValueError(f"No city has at least {MIN_CITY_N} eligible Clean rows")
    fig_height = max(5.0, 0.38 * len(included))
    fig, ax = plt.subplots(figsize=(11.5, fig_height))
    labels = [
        f"{row['city_label_vi']}  (n={_vietnamese_integer(row['n'])})"
        for row in included
    ]
    values = [row["median_vnd_per_m2"] / 1_000_000 for row in included]
    y = np.arange(len(included))
    bars = ax.barh(y, values, color="#367da8", height=0.68)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Trung vị giá rao suy ra (triệu đồng/m²)")
    ax.set_title(
        f"Giá rao chia diện tích theo tỉnh/thành — chỉ nơi có n ≥ {MIN_CITY_N}"
    )
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    pad = max(values) * 0.015 if values else 0.1
    for bar, value in zip(bars, values, strict=True):
        ax.text(
            value + pad,
            bar.get_y() + bar.get_height() / 2,
            _vietnamese_decimal(value, 1),
            va="center",
            fontsize=8,
        )
    ax.set_xlim(0, max(values) * 1.15)
    fig.text(
        0.01,
        0.005,
        "Đây là giá rao chia cho diện tích, không phải giá giao dịch; "
        "không nên hiểu là mức giá thị trường đã xác nhận.",
        ha="left",
        fontsize=8,
        color="#4b5563",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def build() -> dict[str, Any]:
    if not INPUT_PATH.is_file():
        raise FileNotFoundError(f"Frozen dataset not found: {INPUT_PATH}")

    input_bytes = INPUT_PATH.read_bytes()
    payload = json.loads(input_bytes)
    rows = payload.get("records")
    if not isinstance(rows, list):
        raise ValueError(f"Expected a records array in {INPUT_PATH}")
    if len(rows) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS} frozen rows, found {len(rows)} in {INPUT_PATH}"
        )

    status_counts: Counter[str] = Counter()
    city_quality: dict[str, Counter[str]] = defaultdict(Counter)
    clean_rows: list[dict[str, Any]] = []
    city_count_total: Counter[str] = Counter()

    for row in rows:
        city = _city(row)
        raw_status = str(row.get("avm_eligibility") or "").strip().lower()
        status = raw_status if raw_status in STATUS_ORDER[:-1] else "other_or_missing"
        status_counts[status] += 1
        city_quality[city][status] += 1
        city_count_total[city] += 1
        if status == "clean":
            clean_rows.append(row)

    price_values = [
        value
        for row in clean_rows
        if (value := _valid_positive_number(row.get("asking_price_vnd"))) is not None
    ]
    area_values = [
        value
        for row in clean_rows
        if (value := _valid_positive_number(row.get("area_m2"))) is not None
    ]
    price_stats = _distribution_summary(
        price_values,
        clean_rows=len(clean_rows),
        unit="VND",
        display_factor=1_000_000_000,
        display_unit="tỷ đồng",
    )
    area_stats = _distribution_summary(
        area_values,
        clean_rows=len(clean_rows),
        unit="m²",
        display_factor=1.0,
        display_unit="m²",
    )
    city_price_per_m2, city_price_per_m2_below_threshold = _city_price_per_m2(
        clean_rows
    )
    represented_price_cities = {
        row["city"] for row in city_price_per_m2 + city_price_per_m2_below_threshold
    }
    city_price_per_m2_below_threshold.extend(
        {
            "city": city,
            "city_label_vi": _city_label(city),
            "n": 0,
            "reason": "No eligible Clean price-and-area rows",
        }
        for city in city_quality
        if city not in represented_price_cities
    )
    city_price_per_m2_below_threshold.sort(
        key=lambda row: (-row["n"], row["city"].casefold())
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    city_chart = OUTPUT_DIR / "market_city_quality.png"
    top_city_chart = OUTPUT_DIR / "market_top_cities.png"
    clean_chart = OUTPUT_DIR / "market_clean_distributions.png"
    price_m2_chart = OUTPUT_DIR / "market_clean_price_per_m2_by_city.png"
    summary_path = OUTPUT_DIR / "market_summary.json"

    _save_city_quality_chart(city_quality, city_chart)
    top_city_rows = _save_top_city_chart(city_count_total, len(rows), top_city_chart)
    _save_clean_distributions(
        price_values, area_values, price_stats, area_stats, clean_chart
    )
    _save_city_price_per_m2_chart(city_price_per_m2, price_m2_chart)

    city_quality_counts = []
    for city in sorted(city_quality, key=lambda value: value.casefold()):
        city_quality_counts.append(
            {
                "city": city,
                "city_label_vi": _city_label(city),
                "total": sum(city_quality[city].values()),
                "counts_by_avm_eligibility": {
                    status: city_quality[city].get(status, 0) for status in STATUS_ORDER
                },
            }
        )

    summary = {
        "schema_version": "mentor-market-eda-v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "cohort": {
            "snapshot_date": "2026-09-25",
            "dataset_version": "batdongsan-national-avm-v1.6-c51cff8f7c82",
            "rows": len(rows),
            "unique_listings": 10_483,
        },
        "input": {
            "path": INPUT_PATH.relative_to(ROOT).as_posix(),
            "sha256": hashlib.sha256(input_bytes).hexdigest(),
            "note": "Pinned frozen modeling dataset; no live source is read.",
        },
        "counts": {
            "rows": len(rows),
            "status_field": "avm_eligibility",
            "by_status": {
                status: status_counts.get(status, 0) for status in STATUS_ORDER
            },
            "by_city_and_status": city_quality_counts,
        },
        "city_distribution_main_chart": {
            "output": top_city_chart.name,
            "aggregation": "7 tỉnh/thành có nhiều dòng nhất và nhóm Khác",
            "top_city_count": len(top_city_rows) - 1,
            "rows": top_city_rows,
        },
        "clean_distributions": {
            "population": "Rows with avm_eligibility == clean",
            "clipping_note": (
                "Only the plotted x-axis is clipped to P1–P99; all reported "
                "statistics use every valid positive value."
            ),
            "asking_price": price_stats,
            "area": area_stats,
        },
        "asking_price_per_m2_by_city": {
            "population": "Clean rows with positive asking_price_vnd and area_m2",
            "definition": "asking_price_vnd / area_m2",
            "min_city_n": MIN_CITY_N,
            "unit": "VND per m²",
            "note": (
                "Derived from asking prices, not transaction prices; descriptive "
                "only, and shown only where the eligible sample size meets "
                "the threshold."
            ),
            "included_cities": city_price_per_m2,
            "cities_below_min_city_n": city_price_per_m2_below_threshold,
        },
        "outputs": [
            city_chart.name,
            top_city_chart.name,
            clean_chart.name,
            price_m2_chart.name,
        ],
        "primary_chart": top_city_chart.name,
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    summary = build()
    print(f"summary={OUTPUT_DIR / 'market_summary.json'}")
    print(
        f"rows={summary['counts']['rows']}; "
        f"cities={len(summary['counts']['by_city_and_status'])}; "
        f"clean={summary['counts']['by_status']['clean']}; "
        f"top_city_chart={summary['primary_chart']}; "
        f"price_per_m2_cities={len(summary['asking_price_per_m2_by_city']['included_cities'])}"
    )
    print(f"input_sha256={summary['input']['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
