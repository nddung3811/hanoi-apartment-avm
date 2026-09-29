"""Render the manual Geo review package without requiring a desktop GIS."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as PolygonPatch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "quality" / "geo_manual_review_18.geojson"
OUTPUT = ROOT / "reports" / "geo_manual_review_maps"


def rings(geometry: dict) -> list[list[list[float]]]:
    coordinates = geometry["coordinates"]
    if geometry["type"] == "Polygon":
        return coordinates
    if geometry["type"] == "MultiPolygon":
        return [ring for polygon in coordinates for ring in polygon]
    return []


def lines(geometry: dict) -> list[list[list[float]]]:
    coordinates = geometry["coordinates"]
    if geometry["type"] == "LineString":
        return [coordinates]
    if geometry["type"] == "MultiLineString":
        return coordinates
    return rings(geometry)


def points(geometry: dict) -> list[list[float]]:
    if geometry["type"] == "Point":
        return [geometry["coordinates"]]
    return [point for line in lines(geometry) for point in line]


def main() -> None:
    package = json.loads(SOURCE.read_text(encoding="utf-8"))
    cases: dict[str, list[dict]] = {}
    for feature in package["features"]:
        cases.setdefault(feature["properties"]["case_id"], []).append(feature)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    count_alias = {"parks_1km": "distance_park_m"}
    for case_id, features in cases.items():
        subject = features[0]["properties"]["feature"]
        target = count_alias.get(subject, subject)
        visible = [
            feature
            for feature in features
            if feature["properties"]["role"]
            not in {"nearest_candidate", "buffer_count_contributor"}
            or feature["properties"].get("feature") == target
            or feature["properties"].get("feature") == subject
        ]
        xy = [point for feature in visible for point in points(feature["geometry"])]
        xs, ys = zip(*xy, strict=False)
        dx = max(max(xs) - min(xs), 0.002)
        dy = max(max(ys) - min(ys), 0.002)
        pad_x, pad_y = dx * 0.12, dy * 0.12

        fig, ax = plt.subplots(figsize=(9, 9), dpi=150)
        for feature in visible:
            geometry = feature["geometry"]
            props = feature["properties"]
            role = props["role"]
            if role == "metric_buffer":
                for ring in rings(geometry):
                    ax.add_patch(
                        PolygonPatch(
                            ring,
                            closed=True,
                            facecolor="#dbeafe",
                            edgecolor="#2563eb",
                            alpha=0.28,
                            linewidth=1.5,
                        )
                    )
            elif role == "land_share_contributor":
                color = (
                    "#16a34a"
                    if (props.get("union_assigned_area_m2") or 0) > 0
                    else "#a3a3a3"
                )
                for ring in rings(geometry):
                    ax.add_patch(
                        PolygonPatch(
                            ring,
                            closed=True,
                            facecolor=color,
                            edgecolor="#14532d",
                            alpha=0.6,
                            linewidth=1.2,
                        )
                    )
                center = points(geometry)[0]
                ax.annotate(str(props.get("osm_id", "polygon")), center, fontsize=6)
            elif role == "buffer_count_contributor":
                color = "#7c3aed"
                for line in lines(geometry):
                    lx, ly = zip(*line, strict=False)
                    ax.plot(lx, ly, color=color, linewidth=1.5)
                pts = points(geometry)
                cx = sum(p[0] for p in pts) / len(pts)
                cy = sum(p[1] for p in pts) / len(pts)
                ax.scatter(cx, cy, s=45, color=color, zorder=5)
                label = (
                    f"#{props.get('candidate_rank')} {props.get('osm_id')}\n"
                    f"{props.get('computed_distance_m', 0):.0f}m"
                )
                ax.annotate(
                    label,
                    (cx, cy),
                    fontsize=7,
                    xytext=(4, 4),
                    textcoords="offset points",
                )
            elif role == "nearest_candidate":
                pts = points(geometry)
                cx = sum(p[0] for p in pts) / len(pts)
                cy = sum(p[1] for p in pts) / len(pts)
                selected = bool(props.get("selected"))
                color = "#dc2626" if selected else "#f59e0b"
                for line in lines(geometry):
                    lx, ly = zip(*line, strict=False)
                    ax.plot(
                        lx,
                        ly,
                        color=color,
                        linewidth=2.2 if selected else 1.0,
                        alpha=0.9,
                    )
                ax.scatter(
                    cx,
                    cy,
                    s=90 if selected else 35,
                    marker="*" if selected else "o",
                    color=color,
                    zorder=5,
                )
                label = (
                    f"#{props.get('candidate_rank')} {props.get('osm_id')}\n"
                    f"{props.get('computed_distance_m', 0):.0f}m"
                )
                ax.annotate(
                    label,
                    (cx, cy),
                    fontsize=7,
                    xytext=(4, 4),
                    textcoords="offset points",
                )
            elif role == "listing_point":
                x, y = geometry["coordinates"]
                ax.scatter(
                    x, y, s=130, marker="x", linewidths=3, color="#111827", zorder=10
                )
                ax.annotate(
                    "LISTING",
                    (x, y),
                    fontsize=8,
                    fontweight="bold",
                    xytext=(5, -12),
                    textcoords="offset points",
                )

        ax.set_xlim(min(xs) - pad_x, max(xs) + pad_x)
        ax.set_ylim(min(ys) - pad_y, max(ys) + pad_y)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.25)
        ax.set_title(f"{case_id}\n{subject}")
        ax.set_xlabel("longitude")
        ax.set_ylabel("latitude")
        fig.tight_layout()
        fig.savefig(OUTPUT / f"{case_id}.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
