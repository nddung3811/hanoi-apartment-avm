"""Prototype parser scoped to one Batdongsan primary listing container."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from urllib.parse import urlparse

from bs4 import BeautifulSoup, Tag

PARSER_VERSION = "batdongsan-detail-prototype-v0.1.5"

_LISTING_ID_RE = re.compile(r"-pr(?P<id>\d+)(?:\.html)?/?(?:$|[?#])", re.I)
_NUMBER_RE = r"\d+(?:[.,]\d+)?"
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?84|0)(?:[ .-]?\d){8,11}(?!\d)")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
_CONTACT_RE = re.compile(
    r"(?i)\b(?:liên\s*hệ|hotline|zalo|lh)\b\s*:?.{0,120}"
)
_COORDINATE_PATTERNS = (
    re.compile(
        r'["\'](?:lat|latitude)["\']\s*[:=]\s*'
        r"(-?\d{1,3}(?:\.\d+)?)"
        r".{0,180}?"
        r'["\'](?:lng|lon|longitude)["\']\s*[:=]\s*'
        r"(-?\d{1,3}(?:\.\d+)?)",
        re.I | re.S,
    ),
    re.compile(
        r"[?&]q=(-?\d{1,3}(?:\.\d+)?),"
        r"(-?\d{1,3}(?:\.\d+)?)",
        re.I,
    ),
)

# A bare ``Thành phố X`` is not enough to know that X is the listing's
# district-level municipality. Accept it only when a parent province/city is
# also present later in the address. This keeps municipality-level city names
# such as ``Thành phố Hồ Chí Minh`` from being mistaken for districts.
_PARENT_REGION_NAMES = tuple(
    _name
    for _name in (
        "An Giang",
        "Bà Rịa - Vũng Tàu",
        "Bắc Giang",
        "Bắc Kạn",
        "Bạc Liêu",
        "Bắc Ninh",
        "Bến Tre",
        "Bình Định",
        "Bình Dương",
        "Bình Phước",
        "Bình Thuận",
        "Cà Mau",
        "Cần Thơ",
        "Cao Bằng",
        "Đà Nẵng",
        "Đắk Lắk",
        "Đắk Nông",
        "Điện Biên",
        "Đồng Nai",
        "Đồng Tháp",
        "Gia Lai",
        "Hà Giang",
        "Hà Nam",
        "Hà Nội",
        "Hà Tĩnh",
        "Hải Dương",
        "Hải Phòng",
        "Hậu Giang",
        "Hòa Bình",
        "Hưng Yên",
        "Khánh Hòa",
        "Kiên Giang",
        "Kon Tum",
        "Lai Châu",
        "Lâm Đồng",
        "Lạng Sơn",
        "Lào Cai",
        "Long An",
        "Nam Định",
        "Nghệ An",
        "Ninh Bình",
        "Ninh Thuận",
        "Phú Thọ",
        "Phú Yên",
        "Quảng Bình",
        "Quảng Nam",
        "Quảng Ngãi",
        "Quảng Ninh",
        "Quảng Trị",
        "Sóc Trăng",
        "Sơn La",
        "Tây Ninh",
        "Thái Bình",
        "Thái Nguyên",
        "Thanh Hóa",
        "Thừa Thiên Huế",
        "Thành phố Huế",
        "Tiền Giang",
        "Thành phố Hồ Chí Minh",
        "Trà Vinh",
        "Tuyên Quang",
        "Vĩnh Long",
        "Vĩnh Phúc",
        "Yên Bái",
    )
)
_TOP_LEVEL_MUNICIPALITY_NAMES = frozenset(
    {"ha noi", "ho chi minh", "da nang", "can tho", "hai phong", "hue"}
)
_SAME_NAME_PROVINCE_CITIES = frozenset({"tay ninh"})


@dataclass(frozen=True, slots=True)
class BatdongsanDetailRecord:
    """One sanitized, normalized prototype record for one listing URL."""

    parser_version: str
    listing_id: str
    url: str
    title: str | None
    asking_price_vnd: int | None
    price_text: str | None
    area_m2: float | None
    bedrooms: int | None
    bathrooms: int | None
    project: str | None
    district: str | None
    ward: str | None
    full_location: str | None
    floor: str | None
    building_tower: str | None
    legal_status: str | None
    furniture: str | None
    house_orientation: str | None
    balcony_orientation: str | None
    description: str | None
    posting_date: str | None
    latitude: float | None
    longitude: float | None
    multi_unit_listing: bool | None
    multi_unit_evidence: tuple[str, ...]
    parser_warnings: tuple[str, ...]
    source_fields: dict[str, str]


class BatdongsanDetailParser:
    """Parse only ``.re__pr-container`` and selected page metadata."""

    version = PARSER_VERSION

    def parse(self, html: str | bytes, *, url: str) -> BatdongsanDetailRecord:
        """Return one deterministic record without reading recommendation cards."""

        soup = BeautifulSoup(html, "html.parser")
        container = soup.select_one(".re__pr-container")
        if container is None:
            raise ValueError("primary listing container not found")
        primary = container.select_one("#product-detail-web, .re__pr-info")
        if primary is None:
            raise ValueError("primary listing information region not found")

        source_fields: dict[str, str] = {}
        warnings: list[str] = []
        listing_id = self._listing_id(container, url)
        if listing_id is None:
            raise ValueError("listing ID not found in URL or primary config")
        source_fields["listing_id"] = (
            "url" if _LISTING_ID_RE.search(url) else "primary_dom"
        )

        json_ld = _json_ld(soup)
        title = _node_text(primary.select_one("h1.re__pr-title, h1"))
        if title:
            source_fields["title"] = "primary_dom"
        elif isinstance(json_ld.get("name"), str):
            title = _clean_text(json_ld["name"])
            source_fields["title"] = "json_ld"
        title = _sanitize_text(title)

        location = _first_text(
            primary,
            (
                ".re__pr-short-description",
                ".js__pr-address",
                "[class*='address']",
            ),
        )
        if location:
            source_fields["full_location"] = "primary_dom"
        location = _sanitize_text(location)

        short_values = _short_info(primary)
        attributes = _label_values(primary.select(".re__pr-specs-content-item"))
        config = _label_values(
            container.select(".re__pr-config .re__pr-short-info-item")
        )

        price_text = short_values.get("price") or _lookup(
            attributes, "khoang gia", "muc gia", "gia ban", "gia"
        )
        if price_text:
            source_fields["price"] = "primary_dom"
        asking_price = _total_price(price_text)

        area_text = short_values.get("area") or _lookup(attributes, "dien tich")
        area = _area(area_text)
        if area_text:
            source_fields["area"] = "primary_dom"

        bedrooms_text = _lookup(attributes, "so phong ngu", "phong ngu")
        bathrooms_text = _lookup(
            attributes,
            "so phong tam, ve sinh",
            "so phong tam",
            "so toilet",
            "phong tam",
            "nha tam",
            "toilet",
            "wc",
        )
        bedrooms = _integer(bedrooms_text)
        bathrooms = _integer(bathrooms_text)
        if bedrooms_text:
            source_fields["bedrooms"] = "primary_dom"
        if bathrooms_text:
            source_fields["bathrooms"] = "primary_dom"

        description = _description(primary)
        if description:
            source_fields["description"] = "primary_dom"

        project = _project(container)
        if project:
            source_fields["project"] = "primary_dom_breadcrumb"
        district, ward = _administrative_location(location)
        if district:
            source_fields["district"] = "primary_dom"
        if ward:
            source_fields["ward"] = "primary_dom"

        floor = _lookup(attributes, "tang")
        tower = _lookup(attributes, "toa nha", "block", "thap")
        legal = _lookup(attributes, "phap ly")
        furniture = _lookup(attributes, "noi that")
        house_orientation = _orientation(
            _lookup(attributes, "huong nha", "huong cua")
        )
        balcony_orientation = _orientation(
            _lookup(attributes, "huong ban cong")
        )
        fallback_text = " ".join(value for value in (title, description) if value)
        floor, floor_source = _fallback_floor(floor, fallback_text)
        tower, tower_source = _fallback_tower(tower, fallback_text)
        legal, legal_source = _fallback_phrase(
            legal,
            fallback_text,
            (r"sổ\s+(?:đỏ|hồng)[^,.;]{0,40}", r"hđmb", r"hợp đồng mua bán"),
        )
        furniture, furniture_source = _fallback_phrase(
            furniture,
            fallback_text,
            (
                r"full\s+(?:đồ|nội thất)",
                r"nội thất\s+(?:cơ bản|cao cấp)",
                r"nhà thô",
                r"chưa nội thất",
            ),
        )
        for field, value, fallback_source in (
            ("floor", floor, floor_source),
            ("building_tower", tower, tower_source),
            ("legal_status", legal, legal_source),
            ("furniture", furniture, furniture_source),
            ("house_orientation", house_orientation, None),
            ("balcony_orientation", balcony_orientation, None),
        ):
            if value:
                source_fields[field] = fallback_source or "primary_dom"

        posting_date = _lookup(config, "ngay dang")
        if posting_date:
            source_fields["posting_date"] = "primary_dom"
        elif isinstance(json_ld.get("datePublished"), str):
            posting_date = _date_only(json_ld["datePublished"])
            source_fields["posting_date"] = "json_ld"

        latitude, longitude, coordinate_warning = _coordinates(str(soup))
        if latitude is not None:
            source_fields["coordinates"] = "embedded_state"
        if coordinate_warning:
            warnings.append(coordinate_warning)

        multi_unit, multi_evidence = _multi_unit(
            title=title or "",
            description=description or "",
            structured_price=asking_price,
            structured_area=area,
        )
        warnings.extend(
            _sanity_warnings(
                title=title,
                price=asking_price,
                price_text=price_text,
                area=area,
                bedrooms=bedrooms,
                bathrooms=bathrooms,
                location=location,
                latitude=latitude,
                longitude=longitude,
            )
        )
        if multi_unit is True:
            warnings.append("multi_unit_listing")
        elif multi_unit is None:
            warnings.append("multi_unit_uncertain")

        return BatdongsanDetailRecord(
            parser_version=self.version,
            listing_id=listing_id,
            url=_safe_url(url),
            title=title,
            asking_price_vnd=asking_price,
            price_text=_clean_text(price_text),
            area_m2=area,
            bedrooms=bedrooms,
            bathrooms=bathrooms,
            project=project,
            district=district,
            ward=ward,
            full_location=location,
            floor=_clean_text(floor),
            building_tower=_clean_text(tower),
            legal_status=_clean_text(legal),
            furniture=_clean_text(furniture),
            house_orientation=house_orientation,
            balcony_orientation=balcony_orientation,
            description=description,
            posting_date=posting_date,
            latitude=latitude,
            longitude=longitude,
            multi_unit_listing=multi_unit,
            multi_unit_evidence=tuple(multi_evidence),
            parser_warnings=tuple(dict.fromkeys(warnings)),
            source_fields=source_fields,
        )

    @staticmethod
    def _listing_id(container: Tag, url: str) -> str | None:
        match = _LISTING_ID_RE.search(url)
        if match:
            return match["id"]
        for item in container.select(".re__pr-config .re__pr-short-info-item"):
            text = _node_text(item)
            match = re.search(r"mã\s+tin\s+(\d+)", text, re.I)
            if match:
                return match.group(1)
        return None


def _json_ld(soup: BeautifulSoup) -> dict:
    for node in soup.select('script[type="application/ld+json"]'):
        try:
            value = json.loads(node.get_text(strip=True))
        except (TypeError, json.JSONDecodeError):
            continue
        values = value if isinstance(value, list) else [value]
        for item in values:
            if not isinstance(item, dict):
                continue
            if item.get("@type") == "RealEstateListing":
                return {
                    "name": item.get("@name") or item.get("name"),
                    "datePublished": item.get("@datePublished")
                    or item.get("datePublished"),
                }
    return {}


def _short_info(primary: Tag) -> dict[str, str]:
    result: dict[str, str] = {}
    region = primary.select_one(".re__pr-short-info")
    if region is None:
        return result
    for item in region.select(".re__pr-short-info-item"):
        text = _node_text(item)
        folded = _fold(text)
        if folded.startswith("khoang gia") or folded.startswith("muc gia"):
            result["price"] = re.sub(
                r"^(?:Khoảng giá|Mức giá)\s*", "", text, flags=re.I
            )
        elif folded.startswith("dien tich"):
            result["area"] = re.sub(r"^Diện tích\s*", "", text, flags=re.I)
    return result


def _label_values(items: list[Tag]) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in items:
        title = _node_text(
            item.select_one(
                ".re__pr-specs-content-item-title, "
                ".re__pr-short-info-item-title, .title"
            )
        )
        value = _node_text(
            item.select_one(
                ".re__pr-specs-content-item-value, "
                ".re__pr-short-info-item-value, .value"
            )
        )
        if not title or not value:
            text = _node_text(item)
            known = (
                "Ngày đăng",
                "Ngày hết hạn",
                "Loại tin",
                "Mã tin",
            )
            label = next(
                (
                    label
                    for label in known
                    if _fold(text).startswith(_fold(label))
                ),
                None,
            )
            if label:
                title = label
                value = text[len(label) :].strip()
        if title and value:
            result[_fold(title)] = value
    return result


def _lookup(values: dict[str, str], *keys: str) -> str | None:
    for key in keys:
        wanted = _fold(key)
        for label, value in values.items():
            if label == wanted or label.startswith(wanted):
                return value
    return None


def _description(primary: Tag) -> str | None:
    region = primary.select_one(".re__pr-description")
    if region is None:
        return None
    clone = BeautifulSoup(str(region), "html.parser")
    for node in clone.select("script, style, button, .re__section-title"):
        node.decompose()
    text = clone.get_text("\n", strip=True)
    text = re.sub(r"^Thông tin mô tả\s*", "", text, flags=re.I)
    return _sanitize_text(text)


def _project(container: Tag) -> str | None:
    for node in container.select("a, span"):
        text = _node_text(node)
        if not text:
            continue
        match = re.fullmatch(r"Căn hộ chung cư tại\s+(.+)", text, re.I)
        if match:
            return _clean_text(match.group(1))
    return None


def _administrative_location(location: str | None) -> tuple[str | None, str | None]:
    context = location or ""
    district = re.search(r"\b(?:Quận|Huyện|Thị xã)\s+[^,()]+", context, re.I)
    district_name = (
        _clean_text(district.group(0))
        if district
        else _city_named_district(context)
    )
    ward = re.search(r"\b(?:Phường|Xã|Thị trấn)\s+[^,()]+", context, re.I)
    return (
        district_name,
        _clean_text(ward.group(0)) if ward else None,
    )


def _city_named_district(context: str | None) -> str | None:
    if not context:
        return None
    parent_region_names = {_region_name_key(name) for name in _PARENT_REGION_NAMES}
    province_names = parent_region_names - _TOP_LEVEL_MUNICIPALITY_NAMES
    city_segments: list[tuple[str, str, int]] = []
    segments = [segment.strip() for segment in context.split(",")]
    for index, segment in enumerate(segments):
        match = re.fullmatch(
            r"Thành phố\s+([^\W\d_]+(?:[\s-]+[^\W\d_]+){0,3})",
            segment,
            re.I,
        )
        if match is None:
            continue
        candidate_name = _fold(match.group(1))
        city_segments.append((candidate_name, segment, index))

    location_candidates = [
        candidate
        for candidate in city_segments
        if candidate[0] not in _TOP_LEVEL_MUNICIPALITY_NAMES
    ]
    if len({name for name, _, _ in location_candidates}) > 1:
        return None
    if not location_candidates:
        return None

    candidate_name, candidate_segment, candidate_index = location_candidates[0]
    top_level_segments = [
        (name, segment, index)
        for name, segment, index in city_segments
        if name in _TOP_LEVEL_MUNICIPALITY_NAMES
    ]
    if top_level_segments and not any(
        index == candidate_index + 1
        and _region_name_key(segment) in _TOP_LEVEL_MUNICIPALITY_NAMES
        for _, segment, index in top_level_segments
    ):
        return None
    if candidate_index + 1 >= len(segments):
        return None

    parent_name = _region_name_key(segments[candidate_index + 1])
    if parent_name not in parent_region_names:
        return None
    if candidate_name in province_names and (
        candidate_name != parent_name
        or candidate_name not in _SAME_NAME_PROVINCE_CITIES
    ):
        return None
    return candidate_segment


def _region_name_key(value: str) -> str:
    value = re.sub(r"\s*\(.*$", "", value)
    name = re.sub(r"^(?:Tỉnh|Thành phố|TP\.?)\s+", "", value, flags=re.I)
    return _fold(name)


def _total_price(raw: str | None) -> int | None:
    if not raw:
        return None
    text = raw.split("~", 1)[0]
    billion = re.search(rf"({_NUMBER_RE})\s*tỷ\b", text, re.I)
    if billion:
        return round(_decimal(billion.group(1)) * 1_000_000_000)
    million = re.search(rf"({_NUMBER_RE})\s*triệu\b(?!\s*/?\s*m)", text, re.I)
    if million:
        return round(_decimal(million.group(1)) * 1_000_000)
    return None


def _area(raw: str | None) -> float | None:
    if not raw:
        return None
    match = re.search(rf"({_NUMBER_RE})\s*m\s*(?:2|²)\b", raw, re.I)
    return _decimal(match.group(1)) if match else None


def _integer(raw: str | None) -> int | None:
    match = re.search(r"\b(\d{1,2})\b", raw or "")
    return int(match.group(1)) if match else None


def _coordinates(html: str) -> tuple[float | None, float | None, str | None]:
    pairs: list[tuple[float, float]] = []
    for pattern in _COORDINATE_PATTERNS:
        for match in pattern.finditer(html):
            pair = (float(match.group(1)), float(match.group(2)))
            if -90 <= pair[0] <= 90 and -180 <= pair[1] <= 180:
                if pair not in pairs:
                    pairs.append(pair)
    if not pairs:
        return None, None, None
    if len(pairs) > 1:
        return None, None, "multiple_distinct_coordinate_pairs"
    return pairs[0][0], pairs[0][1], None


def _orientation(raw: str | None) -> str | None:
    if not raw:
        return None
    folded = re.sub(r"[^a-z]+", " ", _fold(raw)).strip()
    values = (
        ("dong bac", "NE"),
        ("dong nam", "SE"),
        ("tay nam", "SW"),
        ("tay bac", "NW"),
        ("bac", "N"),
        ("dong", "E"),
        ("nam", "S"),
        ("tay", "W"),
    )
    return next((value for label, value in values if label in folded), None)


def _fallback_floor(raw: str | None, text: str) -> tuple[str | None, str | None]:
    if raw:
        return raw, None
    match = re.search(r"\btầng\s+(\d{1,2}|thấp|trung|cao)\b", text, re.I)
    return (match.group(1), "primary_text") if match else (None, None)


def _fallback_tower(raw: str | None, text: str) -> tuple[str | None, str | None]:
    if raw:
        return raw, None
    match = re.search(
        r"\b(?:tòa|toà|tower|block)\s+([A-Z]{1,3}\d{0,2}(?:\.\d{1,2})?)\b",
        text,
        re.I,
    )
    return (match.group(0), "primary_text") if match else (None, None)


def _fallback_phrase(
    raw: str | None, text: str, patterns: tuple[str, ...]
) -> tuple[str | None, str | None]:
    if raw:
        return raw, None
    for pattern in patterns:
        match = re.search(pattern, text, re.I)
        if match:
            return match.group(0), "primary_text"
    return None, None


def _multi_unit(
    *,
    title: str,
    description: str,
    structured_price: int | None,
    structured_area: float | None,
) -> tuple[bool | None, list[str]]:
    text = f"{title} {description}"
    folded = _fold(text)
    evidence: list[str] = []
    strong_markers = (
        "quy can",
        "danh sach can",
        "bang hang",
        "nhieu can",
        "ngoai ra con",
    )
    weak_markers = ("cac can", "gio hang", "inventory")
    marker = next((item for item in strong_markers if item in folded), None)
    weak_marker = next((item for item in weak_markers if item in folded), None)
    if marker:
        evidence.append(f"explicit:{marker.replace(' ', '_')}")
    elif weak_marker:
        evidence.append(f"explicit:{weak_marker.replace(' ', '_')}")
    areas = {
        _decimal(value)
        for value in re.findall(
            rf"({_NUMBER_RE})\s*m\s*(?:2|²)", text, re.I
        )
    }
    prices = {
        round(_decimal(value) * 1_000_000_000)
        for value in re.findall(rf"({_NUMBER_RE})\s*tỷ\b", text, re.I)
    }
    bedrooms = {
        int(value)
        for value in re.findall(r"\b([1-9])\s*(?:pn|phòng ngủ)\b", folded, re.I)
    }
    if len(areas) >= 2:
        evidence.append("multiple_distinct_areas")
    if len(prices) >= 2:
        evidence.append("multiple_distinct_prices")
    if len(bedrooms) >= 2:
        evidence.append("multiple_bedroom_configurations")
    multiple_dimensions = sum(
        (len(areas) >= 2, len(prices) >= 2, len(bedrooms) >= 2)
    )
    if marker and multiple_dimensions >= 1:
        return True, evidence
    if weak_marker and multiple_dimensions >= 2:
        return True, evidence
    if multiple_dimensions == 3:
        return True, evidence
    if not evidence and structured_price is not None and structured_area is not None:
        return False, []
    if multiple_dimensions == 0 and not marker and not weak_marker:
        return False, []
    return None, evidence


def _sanity_warnings(
    *,
    title: str | None,
    price: int | None,
    price_text: str | None,
    area: float | None,
    bedrooms: int | None,
    bathrooms: int | None,
    location: str | None,
    latitude: float | None,
    longitude: float | None,
) -> list[str]:
    warnings: list[str] = []
    if not title:
        warnings.append("missing_title")
    if price is None:
        warnings.append(
            "unit_or_missing_total_price" if price_text else "missing_price"
        )
    elif price <= 0:
        warnings.append("non_positive_price")
    if area is None:
        warnings.append("missing_area")
    elif area <= 0:
        warnings.append("non_positive_area")
    if bedrooms is not None and not 0 <= bedrooms <= 10:
        warnings.append("implausible_bedrooms")
    if bathrooms is not None and not 0 <= bathrooms <= 10:
        warnings.append("implausible_bathrooms")
    if not location or "ha noi" not in _fold(location):
        warnings.append("hanoi_location_not_confirmed")
    if latitude is not None and longitude is not None:
        if not (20.5 <= latitude <= 21.5 and 105.3 <= longitude <= 106.3):
            warnings.append("coordinates_outside_hanoi_plausibility_box")
    return warnings


def _date_only(raw: str) -> str | None:
    value = raw.strip()[:10]
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError:
        return _clean_text(raw)


def _safe_url(url: str) -> str:
    parsed = urlparse(url)
    return parsed._replace(query="", fragment="").geturl()


def _first_text(node: Tag, selectors: tuple[str, ...]) -> str | None:
    for selector in selectors:
        value = _node_text(node.select_one(selector))
        if value:
            return value
    return None


def _node_text(node: Tag | None) -> str | None:
    return _clean_text(node.get_text(" ", strip=True)) if node else None


def _clean_text(value: str | None) -> str | None:
    if not value:
        return None
    cleaned = " ".join(value.replace("\xa0", " ").split()).strip()
    return cleaned or None


def _sanitize_text(value: str | None) -> str | None:
    value = _clean_text(value)
    if not value:
        return None
    value = _EMAIL_RE.sub("[CONTACT REDACTED]", value)
    value = _PHONE_RE.sub("[CONTACT REDACTED]", value)
    value = _CONTACT_RE.sub("[CONTACT REDACTED]", value)
    return _clean_text(value)


def _fold(value: str | None) -> str:
    normalized = unicodedata.normalize("NFKD", value or "")
    folded = "".join(
        char for char in normalized if not unicodedata.combining(char)
    )
    return folded.lower().replace("đ", "d")


def _decimal(raw: str) -> float:
    value = raw.strip()
    if "," in value and "." in value:
        decimal = "," if value.rfind(",") > value.rfind(".") else "."
        thousands = "." if decimal == "," else ","
        value = value.replace(thousands, "").replace(decimal, ".")
    elif "," in value or "." in value:
        separator = "," if "," in value else "."
        left, right = value.split(separator, maxsplit=1)
        value = left + right if len(right) == 3 else left + "." + right
    return float(value)
