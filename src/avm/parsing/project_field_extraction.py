"""Conservative numeric and milestone claims from one saved project page.

This module does not fetch data. A candidate is evidence, not necessarily a
project-level fact: phase, tower, planned and actual claims remain separate.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from typing import Any

FIELDS = (
    "address",
    "construction_start_year",
    "completion_year",
    "handover_year",
    "num_towers",
    "num_floors",
    "total_units",
    "land_area",
)

_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_COMPONENT_BLOCK = re.compile(r"\bkhoi\s+(?:[a-z0-9]\b|nha\b|can ho\b)")
_NUMBERED_ZONE = re.compile(r"\bkhu\s+\d+\b")
_EXTERNAL_WORK = re.compile(r"\b(?:tuyen duong|duong vanh dai|duong nay|cau |cao toc)")
_NUMBER = r"\d+(?:[.,]\d{1,3})*"
_TOWERS = re.compile(
    rf"\b(?P<n>{_NUMBER})\s*(?:toa(?!\s+lac\b)|block|thap|khoi\s+thap)\b"
)
_UNITS = re.compile(rf"\b(?P<n>{_NUMBER})\s*(?:can ho|can)\b")
_FLOORS = re.compile(r"\b(?P<n>\d{1,3})\s*(?:tang|lau)\b")
_UNITS_PER_FLOOR_PATTERNS = (
    re.compile(rf"\b(?P<n>{_NUMBER})\s+can(?:\s+ho)?\s*/\s*san\b"),
    re.compile(
        rf"\bmoi\s+san(?:\s+(?:co|bo tri|duoc bo tri))?\s*"
        rf"(?P<n>{_NUMBER})\s+can(?:\s+ho)?\b"
    ),
)
_FLOOR_RANGE = re.compile(
    r"\b(?P<lo>\d{1,3})\s*(?:-|den|toi)\s*(?P<hi>\d{1,3})\s*(?:tang|lau)\b"
)
_NON_APARTMENT_UNIT_TYPE = re.compile(
    r"\b(?:so can nha(?: o)?|can nha(?: o)?|small shop|shop villa|"
    r"shophouse|shop house|"
    r"officetel|condotel|can ho luu tru|"
    r"can ho du lich|phong khach san|khach san|nha lien ke|biet thu|"
    r"villa|penthouse|sky villa|soho|lien ke|"
    r"van phong(?: lam viec)? ket hop luu tru|van phong luu tru)\b|\bnha pho\b"
)
_NAMED_COMPONENT_UNITS = re.compile(
    rf"\b(?:toa|thap|block)\s+(?P<name>(?:[a-z][a-z0-9]*\s+)?[a-z]?\d+)\b"
    rf".{{0,150}}?(?:\b(?:tong so|so can ho|gom co|co tong so|cung cap|co)\b"
    rf"\s*[:\-]?|:\s*)"
    rf"(?P<n>{_NUMBER})\s*(?:can ho|can)\b"
)
_NAMED_CLUSTER_UNITS = re.compile(
    rf"\bcum\s+(?P<name>[a-z]\s*\d+)\b.{{0,120}}?"
    rf"\bgom\s+\d+\s+toa\s+va\s+(?P<n>{_NUMBER})\s*(?:can ho|can)\b"
)
_OTHER_BUILDING_COUNTS = re.compile(
    rf"\b(?P<n>{_NUMBER})\s*khoi\s+(?:cong trinh|nha)\b"
)
_APPROXIMATE_NUMBER = re.compile(
    rf"\b(?:khoang|gan|hon|tren|duoi|xap xi)\s*{_NUMBER}\b"
)
_AREA = re.compile(rf"\b(?P<n>{_NUMBER})\s*(?P<unit>m2|ha)\b")
_GENERIC_PROJECT_NAME_WORDS = {
    "apartment",
    "building",
    "can",
    "chung",
    "cong",
    "cu",
    "do",
    "du",
    "khu",
    "ho",
    "house",
    "nha",
    "project",
    "residence",
    "toa",
    "tower",
    "thi",
}
_GENERIC_COMPONENT_WORDS = {
    "cao",
    "co",
    "don",
    "gom",
    "khu",
    "la",
    "nha",
    "nguyen",
    "thap",
    "va",
    "block",
    "toa",
    "trong",
}
_NESTED_SCOPE = re.compile(
    r"\b(?:giai doan\s*\d*|phan khu|khu hon hop|khu cao tang|"
    r"to hop cao tang|khu can ho|moi khu|khu con|lo\s+[a-z0-9]+|trong do|"
    r"nam trong mot phan|la mot phan|mot phan thuoc|"
    r"toa lac trong to hop|thuoc to hop|thua huong)\b"
)
_PARENT_AREA_CONTEXT = re.compile(
    r"\b(?:thuoc|nam trong|thuoc ve)\s+(?:khu do thi|do thi|" r"dai do thi)\b"
)
_YEAR_TRIGGERS = {
    "construction_start_year": re.compile(r"\b(?:khoi cong|bat dau xay dung)\b"),
    "completion_year": re.compile(r"\b(?:hoan thanh|hoan thien|dua vao su dung)\b"),
    "handover_year": re.compile(r"\bban giao\b"),
}
_PARTIAL_COMPLETION = (
    "phan ham",
    "phan tho",
    "ham mong",
    "cot",
    "dam san",
    "san tang",
    "hang muc",
    "he thong",
    "tien ich",
    "cac can ho",
    "shophouse",
    "cat noc",
    "giai doan",
    "phan khu",
    "zone ",
    "toa ",
    "thap ",
    "block ",
)
_PHASE = ("giai doan", "phan khu", "zone ", "toa ", "thap ", "block ")
_PLANNED = ("du kien", "ke hoach", "se ", "ky vong", "du tinh")


def fold(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    return (
        "".join(c for c in normalized if not unicodedata.combining(c))
        .lower()
        .replace("đ", "d")
        .replace("²", "2")
    )


def _fold_with_offsets(value: str) -> tuple[str, list[int]]:
    """Fold Vietnamese text and retain offsets into the exact source string."""

    folded: list[str] = []
    offsets: list[int] = []
    for index, char in enumerate(value):
        for part in unicodedata.normalize("NFKD", char):
            if unicodedata.combining(part):
                continue
            lowered = part.lower().replace("\u0111", "d").replace("\u00b2", "2")
            folded.append(lowered)
            offsets.append(index)
    return "".join(folded), offsets


def local_number(raw: str, *, integer: bool = False) -> int | float | None:
    """Parse Vietnamese thousands and decimal separators without guessing."""

    text = raw.strip().replace(" ", "")
    if not re.fullmatch(_NUMBER, text):
        return None
    if "," in text and "." in text:
        decimal = "," if text.rfind(",") > text.rfind(".") else "."
        thousands = "." if decimal == "," else ","
        text = text.replace(thousands, "").replace(decimal, ".")
    elif "," in text or "." in text:
        separator = "," if "," in text else "."
        parts = text.split(separator)
        if len(parts) > 2 or len(parts[-1]) == 3:
            text = "".join(parts)
        else:
            text = text.replace(separator, ".")
    value = float(text)
    if integer:
        return int(value) if value.is_integer() else None
    return int(value) if value.is_integer() else value


def _project_name_tokens(project_name: str | None) -> list[str]:
    if not project_name:
        return []
    return [
        token
        for token in re.findall(r"[a-z0-9]+", fold(project_name))
        if token not in _GENERIC_PROJECT_NAME_WORDS and len(token) > 1
    ]


def _target_project_context(before: str, project_name: str | None) -> bool:
    """Require a local subject that identifies this project, not a child or peer."""
    clause = re.split(r"[!?;\n]|(?<!\d)\.(?!\d)", before[-220:])[-1]
    tokens = _project_name_tokens(project_name)
    token_spans = [
        match
        for token in tokens
        if (match := re.search(rf"\b{re.escape(token)}\b", clause))
    ]
    if tokens and len(token_spans) == len(tokens):
        first_name_start = min(match.start() for match in token_spans)
        if re.search(
            r"\b(?:phan khu|zone)\b",
            clause[max(0, first_name_start - 150) : first_name_start],
        ):
            return False
        last_name_end = max(match.end() for match in token_spans)
        return _NESTED_SCOPE.search(clause[last_name_end:]) is None

    subject_matches = list(re.finditer(r"\b(?:du an|cong trinh)\b", clause))
    if not subject_matches:
        return False
    subject_tail = clause[subject_matches[-1].end() :]
    return _NESTED_SCOPE.search(subject_tail) is None


def _target_project_name_anchors_clause(before: str, project_name: str | None) -> bool:
    """Require the target title itself in this clause, not a generic "project"."""
    tokens = _project_name_tokens(project_name)
    if not tokens:
        return False
    clause = re.split(r"[!?\n]|(?<!\d)\.(?!\d)", fold(before))[-1]
    title_matches = [
        match
        for token in tokens
        if (match := re.search(rf"\b{re.escape(token)}\b", clause))
    ]
    if len(title_matches) != len(tokens):
        return False
    after_title = clause[max(match.end() for match in title_matches) :]
    project_subject = re.search(
        r"\b(?:du an|cong trinh)\s+"
        r"(?P<name>[a-z0-9]+(?:\s+[a-z0-9]+){0,4})\s+"
        r"(?=(?:co|gom|la|dat|quy mo|toa lac)\b)",
        after_title,
    )
    if project_subject:
        subject_tokens = _project_name_tokens(project_subject["name"])
        if subject_tokens and not all(token in subject_tokens for token in tokens):
            return False
    return True


def _enumerated_component(before: str, after: str, field: str) -> bool:
    list_item = bool(re.search(r"(?:^|\s)[-+]\s*$", before[-18:]))
    starts_list = bool(
        re.search(r"\b(?:gom|bao gom|trong do)\s*:?\s*[-+]\s*$", before[-45:])
    )
    if field == "num_towers":
        return bool(
            starts_list
            or re.search(
                r"\b\d+\s*(?:toa|block|thap)\b.{0,60}[+]\s*\d+\s*"
                r"(?:toa|block|thap)\b",
                before[-150:] + after[:100],
            )
        )
    return list_item or starts_list


def _tower_count_is_subtotal(normalized: str, match: re.Match[str], value: int) -> bool:
    local = normalized[max(0, match.start() - 170) : match.end() + 430]
    listed = [
        local_number(item["n"], integer=True)
        for item in re.finditer(r"[+]\s*(?P<n>\d+)\s*(?:toa|block|thap)\b", local)
    ]
    listed = [count for count in listed if count is not None]
    if len(listed) >= 2 and sum(listed) != value:
        return True
    ranges = [
        (int(item["lo"]), int(item["hi"]))
        for item in re.finditer(
            r"\b[a-z]\s*(?P<lo>\d+)\s*(?:den|-)\s*[a-z]?\s*(?P<hi>\d+)\b",
            local,
        )
    ]
    return len(ranges) >= 2 and sum(hi - lo + 1 for lo, hi in ranges) != value


def _conflicting_project_block_tower_counts(
    description: str | None, project_name: str | None
) -> bool:
    if not description:
        return False
    normalized = fold(description)
    for block_match in re.finditer(r"\b(?P<n>\d+)\s*blocks?\b", normalized):
        after = normalized[block_match.end() : block_match.end() + 100]
        tower_match = re.search(
            r"\b(?:co|gom|bao gom)\s+(?P<n>\d+)\s*(?:toa|thap)\b", after
        )
        if not tower_match or int(block_match["n"]) == int(tower_match["n"]):
            continue
        before = normalized[max(0, block_match.start() - 220) : block_match.start()]
        title_tokens = _project_name_tokens(project_name)
        distinctive_tokens = [token for token in title_tokens if len(token) >= 5]
        title_mentioned = any(
            re.search(rf"\b{re.escape(token)}\b", before)
            for token in distinctive_tokens
        )
        if _target_project_context(before, project_name) or title_mentioned:
            return True
    return False


def _per_component_units(
    before: str, after: str, project_name: str | None = None
) -> bool:
    local_before = before[-100:]
    named_component = re.search(
        r"\b(?:toa|thap|block|don nguyen)\s+(?P<name>[a-z0-9]+)\b",
        local_before,
    )
    title_tokens = set(_project_name_tokens(project_name))
    component_name = named_component["name"] if named_component else ""
    component_list = bool(
        re.search(r"\b\d+\s*(?:toa|thap|block)\b", local_before)
        or re.search(
            r"\b(?:toa|thap|block)\s+[a-z0-9]+\s*(?:,|va|&)\s*"
            r"(?:(?:toa|thap|block)\s*)?[a-z0-9]+\b",
            local_before,
        )
    )
    is_named_child = bool(
        named_component
        and not component_list
        and component_name not in _GENERIC_COMPONENT_WORDS
        and component_name not in title_tokens
    )
    return is_named_child or bool(
        _nested_masterplan_component_units(local_before, project_name)
        or re.search(
            r"\b(?:moi|tren moi|tren)\s+(?:1\s+|mot\s+)?"
            r"(?:san|tang|toa|block|don nguyen)\s*$",
            before[-65:],
        )
        or re.match(
            r"\s*(?:/\s*(?:san|tang)|(?:tren|moi)\s+"
            r"(?:(?:moi|1|mot)\s+)?(?:san|tang|don nguyen))\b",
            after,
        )
        or re.search(
            r"\b(?:mot|moi)\s+san\b.{0,45}\b(?:bao gom|co)\s*$",
            before[-90:],
        )
        or re.search(
            r"\b(?:moi|trong moi)\s+don nguyen\b.{0,30}\b(?:gom|co)\s*$",
            before[-95:],
        )
        or re.search(
            r"\b(?:cua|tai)\s+(?:toa|block|don nguyen)\b",
            before[-55:],
        )
        or re.search(
            r"\btoa\s+(?:van phong|thuong mai|can ho)\b.{0,45}\b"
            r"(?:thuoc du an|cua du an)\b",
            before[-110:],
        )
    )


def _nested_masterplan_component_units(before: str, project_name: str | None) -> bool:
    project = fold(project_name or "")
    local = before[-180:]
    master_plan_title = bool(
        re.search(r"\b(?:khu do thi|dai do thi|khu dan cu)\b", project)
    )
    named_block_pair = bool(
        re.search(
            r"\b(?:ct|hh)\s*[a-z]?\d+\s+(?:va|&|and)\s*" r"(?:ct|hh)?\s*[a-z]?\d+\b",
            local,
        )
    )
    master_plan_area = bool(
        re.search(rf"\b{_NUMBER}\s*ha\b", local)
        or re.search(
            r"\b(?:dien tich\s+(?:khu\s+)?dat|quy\s+dat|quy mo dat|"
            r"dat quy hoach|tren khu dat|tren quy dat|khu dat|khuon vien)\b",
            local,
        )
    )
    explicit_project_total = bool(
        re.search(
            r"\b(?:toan bo du an|toan khu|toan bo khu|tong so can ho toan khu)\b",
            local,
        )
    )
    return (
        master_plan_title
        and named_block_pair
        and master_plan_area
        and not explicit_project_total
    )


def _mixed_unit_type_context(before: str, unit_text: str, after: str) -> bool:
    local = before[-120:] + " " + unit_text + " " + after[:150]
    apartment_mixed = bool(
        re.search(
            r"\bcan ho(?:\s+chung cu)?\s*(?:va|,)\s*(?:phong )?khach san\b",
            local,
        )
        or re.search(r"\bcan ho(?:\s+chung cu)?\s*(?:va|,)\s*officetel\b", local)
    )
    combined_condotel_count = bool(
        unit_text.endswith(" can")
        and re.search(
            r"\b(?:khach san|phong khach san)\b.{0,30}\bva\s+condotel\b",
            local,
        )
        and re.search(r"\b(?:tong cong|tong so)\b", before[-85:])
    )
    return apartment_mixed or combined_condotel_count


def _explicit_apartment_count_label(before: str) -> bool:
    return bool(
        re.search(
            r"\b(?:(?:tong so|so luong)\s+)?can ho\s*" r"(?:la\s*)?[:\-]?\s*$",
            before[-90:],
        )
    )


def _count_has_mixed_unit_breakdown(after: str) -> bool:
    if not re.match(r"\s*[,;:.()]?\s*(?:gom|bao gom|trong do)\b", after):
        return False
    breakdown = _before_additive_boundary(after)
    return bool(re.search(_NON_APARTMENT_UNIT_TYPE, breakdown[:220]))


def _has_unquantified_officetel_floor_type(text: str) -> bool:
    floor_range = r"\btang\s+\d{1,3}\s*(?:-|den|toi)\s*\d{1,3}\b"
    return bool(
        re.search(rf"{floor_range}.{{0,60}}\bofficetel\b", text)
        or re.search(rf"\bofficetel\b.{{0,60}}{floor_range}", text)
    )


def _before_additive_boundary(text: str) -> str:
    strong_boundary = re.search(
        r"\b(?:ngoai ra|them vao do|ben canh do|ngoai cac|" r"cung voi do|dong thoi)\b",
        text,
    )
    weak_boundaries = [
        match.start()
        for match in re.finditer(
            r"\b(?:cong them|them nua|cung luc do|chua ke)\b", text
        )
        if re.search(r"[.;:!?]\s*$", text[: match.start()])
    ]
    boundaries = weak_boundaries
    if strong_boundary:
        boundaries = [*boundaries, strong_boundary.start()]
    return text[: min(boundaries)] if boundaries else text


def _description_claim_targets_project(
    claim: dict[str, Any], description: str | None, project_name: str | None
) -> bool:
    folded_raw = fold(claim.get("raw", ""))
    if re.search(r"\bcan ho\s+shophouse\b", folded_raw):
        return False
    if claim.get("scope") == "project_total_explicit":
        return True
    if not description or not project_name:
        return False
    raw = claim.get("raw", "")
    if re.search(
        r"\b(?:quy mo|so luong can ho|tong so can ho|tong cong)\s*[:\-]",
        folded_raw,
    ):
        return True
    position = description.find(raw) if raw else -1
    if position < 0:
        return False
    local = fold(
        description[
            max(0, position - 260) : min(len(description), position + len(raw) + 150)
        ]
    )
    return any(
        re.search(rf"\b{re.escape(token)}\b", local)
        for token in _project_name_tokens(project_name)
        if len(token) >= 5
    )


def _sentence_has_other_named_project(sentence: str, project_name: str | None) -> bool:
    name_pattern = re.compile(
        r"\b(?P<name>[A-ZÀ-ỸĐ][\wÀ-ỹĐđ&.-]*"
        r"(?:\s+[A-ZÀ-ỸĐ][\wÀ-ỹĐđ&.-]*){1,4})"
        r"\s+(?=(?:có|gồm|bao gồm|là|đạt|quy mô)\b)"
    )
    target_tokens = set(_project_name_tokens(project_name))
    for match in name_pattern.finditer(sentence):
        prefix = fold(sentence[: match.start()]).strip()
        if re.search(r"\b(?:tại|ở|thuộc|của|trong khu vực)\s*$", prefix):
            continue
        candidate_tokens = set(_project_name_tokens(match["name"]))
        if candidate_tokens and target_tokens and candidate_tokens <= target_tokens:
            continue
        return True
    return False


def _conflicting_structured_count_claim(
    field: str,
    claims: list[dict[str, Any]],
    description: str | None,
    project_name: str | None,
) -> bool:
    source_prefix = (
        "scale.number_of_towers" if field == "num_towers" else "scale.number_of_units"
    )
    structured_values = {
        claim["value"]
        for claim in claims
        if claim.get("source") in {source_prefix, "scale.raw"}
        and claim.get("scope")
        not in {"per_component", "non_apartment_units", "approximate"}
    }
    if not structured_values:
        return False

    total_cues = (
        r"\b(?:quy mo|toan khu|tong cong|du an|cong trinh|gom|bao gom)\b"
        if field == "num_towers"
        else r"\b(?:tong so|tong cong|so luong can ho|cung cap|cung ung|quy mo)\b"
    )
    ignored_scopes = {
        "per_component",
        "component_or_phase",
        "non_apartment_units",
        "non_apartment_towers",
        "non_tower_blocks",
        "component_floor",
    }
    for claim in claims:
        if claim.get("source") != "description":
            continue
        if claim.get("value") in structured_values:
            continue
        count_pattern = _TOWERS if field == "num_towers" else _UNITS
        original_raw = str(claim.get("raw", ""))
        for original_sentence in re.split(r"[!?;\n]|(?<!\d)\.(?!\d)", original_raw):
            raw = fold(original_sentence)
            for count_match in count_pattern.finditer(raw):
                if local_number(count_match["n"], integer=True) != claim.get("value"):
                    continue
                if _is_approximate_count(raw, count_match.start()):
                    continue
                if _is_floor_density_count(raw, count_match.start(), count_match.end()):
                    continue
                count_before = raw[: count_match.start()]
                explicit_total_label = (
                    field == "total_units"
                    and _explicit_apartment_count_label(count_before)
                )
                category_total_label = bool(
                    field == "total_units"
                    and re.search(
                        r"\b(?:tong so|tong cong|so luong|cung cap|cung ung|quy mo)\b"
                        r".{0,100}\bcan ho\b",
                        count_before,
                    )
                )
                sentence_is_target = _target_project_name_anchors_clause(
                    count_before, project_name
                ) or _target_project_context(count_before, project_name)
                if not sentence_is_target:
                    sentence_start = max(
                        (
                            boundary.end()
                            for boundary in re.compile(
                                r"[!?;\n]|(?<!\d)\.(?!\d)",
                            ).finditer(raw, 0, count_match.start())
                        ),
                        default=0,
                    )
                    previous_sentence = raw[:sentence_start].split(".")[-1]
                    sentence_is_target = _target_project_name_anchors_clause(
                        previous_sentence, project_name
                    ) and not _sentence_has_other_named_project(
                        original_sentence, project_name
                    )
                page_level_unit_category = bool(
                    category_total_label
                    and not _sentence_has_other_named_project(
                        original_sentence, project_name
                    )
                )
                targeted = (
                    claim.get("scope") == "project_total_explicit"
                    or sentence_is_target
                    or page_level_unit_category
                    or (
                        field == "num_towers"
                        and _description_claim_targets_project(
                            claim, description, project_name
                        )
                        and not _sentence_has_other_named_project(
                            original_sentence, project_name
                        )
                    )
                )
                if not targeted:
                    continue
                phase_scoped = field == "total_units" and (
                    _count_is_phase_scoped(raw, count_match.start())
                    or _phase_limited_count_conflict(field, claim.get("value", -1), raw)
                )
                after_count = raw[count_match.end() :].lstrip()
                if field == "total_units" and _NON_APARTMENT_UNIT_TYPE.match(
                    after_count
                ):
                    continue
                if re.search(r"\bcan ho\s+shophouse\b", raw):
                    continue
                if claim.get("scope") in ignored_scopes and not (
                    explicit_total_label and not phase_scoped
                ):
                    continue
                if not (
                    claim.get("scope")
                    in {"project_unknown", "project_total_explicit", "approximate"}
                    or re.search(total_cues, raw)
                ):
                    continue
                return True

    if description and project_name and structured_values:
        normalized = fold(description)
        count_pattern = _TOWERS if field == "num_towers" else _UNITS
        boundary = re.compile(r"[!?;\n]|(?<!\d)\.(?!\d)")
        for match in count_pattern.finditer(normalized):
            if field == "num_towers" and _tower_count_is_floor_plan_label(
                normalized, match.start(), match.end()
            ):
                continue
            if field == "total_units" and _is_approximate_count(
                normalized, match.start()
            ):
                continue
            if field == "total_units" and _is_floor_density_count(
                normalized, match.start(), match.end()
            ):
                continue
            if field == "total_units" and _NON_APARTMENT_UNIT_TYPE.match(
                normalized[match.end() :].lstrip()
            ):
                continue
            value = local_number(match["n"], integer=True)
            if value is None or value in structured_values:
                continue
            before = normalized[max(0, match.start() - 300) : match.start()]
            after = normalized[match.end() : match.end() + 120]
            if field == "num_towers" and (
                _tower_count_is_subtotal(normalized, match, value)
                or _tower_phase_count_claim_scope(before, project_name)
                or _tower_parent_component_count_scope(before, project_name)
            ):
                continue
            if field == "total_units" and (
                _per_component_units(before, after, project_name)
                or _unit_count_is_subtotal(normalized, match, value, project_name)
            ):
                continue
            sentence_start = max(
                (
                    item.end()
                    for item in boundary.finditer(normalized, 0, match.start())
                ),
                default=0,
            )
            sentence_before = normalized[
                max(sentence_start, match.start() - 280) : match.start()
            ]
            targeted = _target_project_name_anchors_clause(
                sentence_before, project_name
            ) or _target_project_context(sentence_before, project_name)
            if not targeted:
                previous_start = max(
                    (
                        item.end()
                        for item in boundary.finditer(
                            normalized,
                            max(0, sentence_start - 300),
                            sentence_start,
                        )
                    ),
                    default=max(0, sentence_start - 300),
                )
                previous = normalized[previous_start:sentence_start]
                current_end = boundary.search(normalized, match.end())
                current = normalized[
                    sentence_start : current_end.start()
                    if current_end
                    else len(normalized)
                ]
                targeted = _target_project_name_anchors_clause(
                    previous, project_name
                ) and not _sentence_has_other_named_project(current, project_name)
            if targeted:
                return True

    if field == "num_towers" and description:
        normalized, _ = _fold_with_offsets(description)
        for match in _OTHER_BUILDING_COUNTS.finditer(normalized):
            value = local_number(match["n"], integer=True)
            if value is None or value in structured_values:
                continue
            before = normalized[max(0, match.start() - 240) : match.start()]
            title_tokens = [
                token for token in _project_name_tokens(project_name) if len(token) >= 5
            ]
            if not title_tokens or not any(
                re.search(rf"\b{re.escape(token)}\b", before) for token in title_tokens
            ):
                continue
            return True
    return False


def _phase_limited_count_conflict(
    field: str,
    value: int | float,
    description: str | None,
    *,
    candidate_span: tuple[int, int] | None = None,
) -> bool:
    if field != "total_units" or not description:
        return False
    phase_marker = re.compile(r"\b(?:giai doan\s*\d+|phase\s*\d+|phan khu)\b")
    sentence_boundary = re.compile(r"[!?;\n]|(?<!\d)\.(?!\d)")
    normalized = fold(description)
    project_total_subject = re.compile(
        r"\b(?:toan bo du an|toan du an|quy mo toan bo du an)\b"
        r".{0,100}\b(?:tong so|tong cong|co quy mo|gom|bao gom)\b"
    )
    phase_limited_match = False
    if candidate_span is not None:
        match = _UNITS.match(normalized, candidate_span[0])
        if (
            match is None
            or match.end() != candidate_span[1]
            or local_number(match["n"], integer=True) != value
        ):
            return False
        matching_counts = [match]
    else:
        matching_counts = [
            match
            for match in _UNITS.finditer(normalized)
            if local_number(match["n"], integer=True) == value
        ]
    for match in matching_counts:
        local_context_start = max(0, match.start() - 300)
        sentence_start = max(
            (
                boundary.end()
                for boundary in sentence_boundary.finditer(
                    normalized, local_context_start, match.start()
                )
            ),
            default=local_context_start,
        )
        next_boundary = sentence_boundary.search(normalized, match.end())
        sentence_end = next_boundary.start() if next_boundary else len(normalized)
        sentence = normalized[sentence_start:sentence_end]
        local_match_start = match.start() - sentence_start
        local_match_end = match.end() - sentence_start
        before = sentence[:local_match_start]
        after = sentence[local_match_end:]

        # A separate, explicit whole-project statement for this same count is
        # stronger evidence than a nearby phase mention.
        if project_total_subject.search(before[-180:]):
            return False

        # A phase marker elsewhere in the same sentence is not enough to assign
        # this count to that phase. Require a nearby grammatical link to it.
        phase_labeled_before = False
        for marker in phase_marker.finditer(before):
            between = before[marker.end() :]
            if len(between) <= 85 and re.search(
                r"\b(?:co|gom|bao gom|quy mo|tong so|tong cong|giao)\b",
                between,
            ):
                phase_labeled_before = True
                break
        phase_labeled_after = bool(
            re.match(
                r"\s*(?:,?\s*(?:o|tai|thuoc|cua)\s+)?"
                r"(?:giai doan\s*\d+|phase\s*\d+|phan khu)\b",
                after[:75],
            )
        )
        if not (phase_labeled_before or phase_labeled_after):
            continue
        phase_limited_match = True
    return phase_limited_match


def _mixed_scale_unit_scope(scale: dict[str, str] | None) -> bool:
    if not scale or not scale.get("number_of_units") or not scale.get("raw"):
        return False
    raw = fold(scale["raw"])
    structured_units = _numeric_claims(
        "total_units",
        scale["number_of_units"],
        "scale.number_of_units",
        structured=True,
    )
    structured_values = {claim["value"] for claim in structured_units}
    if not structured_values:
        return False
    if _scale_units_label_is_apartment_only(scale):
        return False
    # Some scale labels attach one number to a list of apartment and
    # commercial product categories. A count in that list is not an
    # apartment-only total unless the source label says so explicitly.
    if re.search(
        r"\b\d[\d.,]*\s+can ho(?:\s+chung cu)?\s*[,;]\s*"
        r"(?:thuong mai|dich vu|van phong|shophouse|officetel|condotel)\b",
        raw,
    ):
        return True
    apartment_values: set[int] = set()
    for match in _UNITS.finditer(raw):
        if not match.group().endswith("can ho"):
            continue
        value = local_number(match["n"], integer=True)
        if value is not None:
            apartment_values.add(value)
    if re.search(r"\b\d+\s+toa\s+(?:can ho|chung cu)\b", raw) and re.search(
        r"\b\d+\s+toa\s+soho\b", raw
    ):
        return not structured_values.intersection(apartment_values)
    has_other_home_types = bool(
        re.search(
            r"\b(?:biet thu|nha pho|nha lien ke|lien ke|shophouse|soho|"
            r"officetel|condotel|villa)\b",
            raw,
        )
    )
    return bool(
        apartment_values
        and has_other_home_types
        and not structured_values.intersection(apartment_values)
    )


def _tower_role_assignments(
    text: str | None,
    project_name: str | None = None,
    *,
    require_project_context: bool = False,
) -> dict[str, str]:
    """Return named tower roles explicitly stated for the target project."""
    if not text:
        return {}
    normalized = fold(text)
    pattern = re.compile(
        r"\b(?:toa|thap)\s+(?P<id>[a-z0-9]+)\s+"
        r"(?:la|duoc\s+su\s+dung\s+lam|duoc\s+dung\s+lam|bo\s+tri\s+lam)\s+"
        r"(?P<role>can ho(?:\s+(?:o|luu tru|du lich(?:\s+nghi duong)?|nghi duong))?|"
        r"chung cu|van phong|khach san|officetel|condotel)\b"
    )
    roles: dict[str, str] = {}
    for match in pattern.finditer(normalized):
        if require_project_context:
            sentence_boundary = re.compile(r"[!?\n]|(?<!\d)\.(?!\d)")
            sentence_start = max(
                (
                    boundary.end()
                    for boundary in sentence_boundary.finditer(
                        normalized, 0, match.start()
                    )
                ),
                default=0,
            )
            sentence = normalized[sentence_start : match.start()]
            if not _target_project_name_anchors_clause(sentence, project_name):
                continue
        role = (
            "apartment"
            if match["role"] in {"can ho", "can ho o", "chung cu"}
            else "other"
        )
        tower_id = match["id"]
        if tower_id in roles and roles[tower_id] != role:
            roles[tower_id] = "conflict"
        else:
            roles[tower_id] = role
    return roles


def _apartment_tower_assignment(
    claims: list[dict[str, Any]],
    scale: dict[str, str] | None,
    description: str | None,
    project_name: str | None,
) -> tuple[int | None, bool, str | None]:
    """Resolve named tower roles only when the stated inventory is complete."""
    roles = _tower_role_assignments(scale.get("raw") if scale else None)
    for tower_id, role in _tower_role_assignments(
        description, project_name, require_project_context=True
    ).items():
        if tower_id in roles and roles[tower_id] != role:
            roles[tower_id] = "conflict"
        else:
            roles[tower_id] = role
    apartment_count = sum(role == "apartment" for role in roles.values())
    other_count = sum(role == "other" for role in roles.values())
    if not roles:
        return None, False, None
    if "conflict" in roles.values() or (other_count and not apartment_count):
        return None, True, None
    if not apartment_count or not other_count:
        return None, False, None

    count_values = {
        int(claim["value"])
        for claim in claims
        if isinstance(claim.get("value"), int | float)
        and str(claim.get("source", "")).startswith("scale.")
        and claim.get("scope") not in {"approximate", "non_apartment_towers"}
    }
    if len(count_values) != 1:
        return None, True, None
    total_count = next(iter(count_values))
    if len(roles) != total_count or "conflict" in roles.values():
        return None, True, None
    evidence = "; ".join(
        claim.get("raw", "")
        for claim in claims
        if claim.get("value") == total_count
        and claim.get("source") in {"scale.raw", "scale.number_of_towers"}
    )
    return apartment_count, False, evidence


def _anonymous_tower_roles(
    description: str | None, project_name: str | None
) -> tuple[int, int] | None:
    """Count a complete role pair only in a sentence about the target project."""
    if not description or not project_name:
        return None
    normalized = fold(description)
    patterns = (
        re.compile(
            r"\b(?P<total>\d+)\s+toa thap\b.{0,80}?"
            r"\btoa thap can ho\b.{0,100}?"
            r"\btoa thap (?:thuong mai|dich vu|van phong|khach san)\b"
        ),
        re.compile(
            r"\b(?P<total>\d+)\s+toa thap\b.{0,80}?"
            r"\btoa can ho\b.{0,100}?"
            r"\btoa (?:thuong mai|dich vu|van phong|khach san)\b"
        ),
    )
    lodging = re.compile(
        r"\b(?:condotel|can ho khach san|can ho du lich|can ho nghi duong|"
        r"can ho luu tru|khach san nghi duong)\b"
    )
    for sentence_match in re.finditer(r"[^.!?;\n]+", normalized):
        sentence = sentence_match.group()
        if lodging.search(sentence):
            continue
        for pattern in patterns:
            match = pattern.search(sentence)
            if (
                match
                and int(match["total"]) == 2
                and _target_project_name_anchors_clause(
                    sentence[: match.start()], project_name
                )
            ):
                return 1, 2
    return None


def _commercial_project_title_without_apartments(
    project_name: str | None,
) -> bool:
    if not project_name:
        return False
    title = fold(project_name)
    commercial_title = re.search(
        r"\b(?:trung tam thuong mai|shopping center|shopping mall|"
        r"toa nha van phong|office tower|khach san)\b",
        title,
    )
    return bool(commercial_title)


def _tower_count_has_lodging_scope(
    description: str | None,
    project_name: str | None,
) -> bool:
    """Keep generic tower counts unresolved for projects sold as lodging stock."""
    if not description:
        return False
    normalized = fold(description)
    lodging = re.compile(
        r"\b(?:condotel|can ho khach san|can ho du lich|can ho nghi duong|"
        r"can ho luu tru|khach san nghi duong)\b"
    )
    branded_operation = re.compile(
        r"\bbranded residence\b.{0,200}?"
        r"\b(?:thuong hieu )?(?:khach san|hotel brand)\b.{0,90}?"
        r"\b(?:quan ly|van hanh|managed|operated)\b"
    )
    title_tokens = _project_name_tokens(project_name)
    boundary = re.compile(r"[.!?;\n]|(?<!\d)\.(?!\d)")
    title_suggests_lodging = bool(
        re.search(
            r"\b(?:resort|hotel|khach san|condotel|nghi duong)\b",
            fold(project_name or ""),
        )
    )
    lodging_matches = sorted(
        [*lodging.finditer(normalized), *branded_operation.finditer(normalized)],
        key=lambda match: match.start(),
    )
    for match in lodging_matches:
        sentence_start = max(
            (item.end() for item in boundary.finditer(normalized, 0, match.start())),
            default=0,
        )
        next_boundary = boundary.search(normalized, match.end())
        sentence_end = next_boundary.start() if next_boundary else len(normalized)
        clause = normalized[sentence_start:sentence_end]
        before = normalized[sentence_start : match.start()]
        has_target_title = bool(title_tokens) and all(
            re.search(rf"\b{re.escape(token)}\b", clause) for token in title_tokens
        )
        prior_context = normalized[max(0, match.start() - 500) : match.start()]
        target_nearby = bool(title_tokens) and all(
            re.search(rf"\b{re.escape(token)}\b", prior_context)
            for token in title_tokens
        )
        if (
            has_target_title
            or _target_project_context(before, project_name)
            or (title_suggests_lodging and target_nearby)
        ):
            return True
    return False


def _tower_count_has_unassigned_mixed_use_scope(
    claims: list[dict[str, Any]], description: str | None, project_name: str | None
) -> bool:
    """Keep a generic tower count unresolved when nearby uses are mixed."""
    if not description or not project_name:
        return False
    normalized = fold(description)
    tower_values = {
        int(claim["value"])
        for claim in claims
        if isinstance(claim.get("value"), int | float)
        and claim.get("scope") not in {"approximate", "non_apartment_towers"}
    }
    if not any(value > 1 for value in tower_values):
        return False
    for claim in claims:
        if not str(claim.get("source", "")).startswith("scale.") or claim.get(
            "scope"
        ) in {"approximate", "non_apartment_towers"}:
            continue
        raw = fold(str(claim.get("raw", "")))
        if any(
            re.search(
                rf"\b{value}\s+(?:toa|block)\s+(?:chung cu|can ho|apartment)\b",
                raw,
            )
            for value in tower_values
        ):
            return False
    title_tokens = [
        token for token in _project_name_tokens(project_name) if len(token) >= 3
    ]
    if not title_tokens:
        return False
    apartment_use = re.compile(r"\b(?:can ho|chung cu|apartment|residential)\b")
    other_use = re.compile(r"\b(?:officetel|office|van phong|khach san|hotel)\b")
    mixed_product_list = re.compile(
        r"\bloai hinh(?: san pham)?\b[^.!?;\n]{0,220}"
        r"\bcan ho\b[^.!?;\n]{0,150}\b(?:shopoffice|biet thu|villa)\b"
    )
    segments = re.split(r"[.!?;\n]+|(?<!\d)\.(?!\d)", normalized)
    mixed_use_labels = re.compile(r"^\s*(?:loai hinh|quy mo|san pham|product type)\b")
    neighboring_project = re.compile(
        r"\b(?:du an ben canh|du an khac|khu ben can|can ho ben canh)\b"
    )
    for index, segment in enumerate(segments):
        if not other_use.search(segment) or not apartment_use.search(segment):
            continue
        if neighboring_project.search(segment):
            continue
        title_is_local = all(
            re.search(rf"\b{re.escape(token)}\b", segment) for token in title_tokens
        )
        if not title_is_local and index and mixed_use_labels.match(segment):
            previous = segments[index - 1]
            title_is_local = all(
                re.search(rf"\b{re.escape(token)}\b", previous)
                for token in title_tokens
            )
        if title_is_local:
            return True
    for match in mixed_product_list.finditer(normalized):
        local = normalized[max(0, match.start() - 300) : match.end() + 100]
        if all(re.search(rf"\b{re.escape(token)}\b", local) for token in title_tokens):
            return True
    return False


def _description_aliases_foreign_project(
    description: str | None, project_name: str | None
) -> bool:
    """Detect an opening description that names another project before the title."""
    if not description or not project_name:
        return False
    normalized = fold(description[:320])
    match = re.match(
        r"\s*(?P<other>[a-z0-9][a-z0-9 &.'/-]{2,60}?)\s*[-–—]\s*"
        r"(?:chung cu|can ho)\s+(?P<alias>[^.!?;\n]{2,100})",
        normalized,
    )
    if not match:
        return False
    target_tokens = set(_project_name_tokens(project_name))
    alias_tokens = set(_project_name_tokens(match["alias"]))
    other_tokens = set(_project_name_tokens(match["other"]))
    return bool(
        target_tokens
        and target_tokens <= alias_tokens
        and other_tokens
        and not target_tokens.intersection(other_tokens)
    )


def _tower_count_phase_scope_conflict(
    description: str | None,
    project_name: str | None,
    claims: list[dict[str, Any]],
) -> bool:
    """Keep a phase/subproject count from replacing a distinct project total."""
    if not description or not project_name:
        return False
    title = fold(project_name)
    if re.search(r"\b(?:giai doan\s*\d+|phase\s*\d+|[a-z]?\d{1,3}t)\b", title):
        return False
    normalized = fold(description)
    explicit_total_values = {
        int(claim["value"])
        for claim in claims
        if claim.get("source") == "description"
        and claim.get("scope") == "project_total_explicit"
        and isinstance(claim.get("value"), int | float)
    }
    for count in _TOWERS.finditer(normalized):
        if _tower_count_is_floor_plan_label(normalized, count.start(), count.end()):
            continue
        count_value = local_number(count["n"], integer=True)
        is_scoped_count = _tower_phase_count_claim_scope(
            normalized[: count.start()], project_name
        ) or _tower_parent_component_count_scope(
            normalized[: count.start()], project_name
        )
        if not is_scoped_count:
            continue
        if count_value is None:
            continue
        if explicit_total_values:
            continue
        scale_values = {
            int(claim["value"])
            for claim in claims
            if str(claim.get("source", "")).startswith("scale.")
            and isinstance(claim.get("value"), int | float)
        }
        if scale_values and count_value not in scale_values:
            continue
        return True
    return False


def _tower_phase_count_claim_scope(before: str, project_name: str | None) -> bool:
    """Whether this count follows a phase of the parent project named in title."""
    title = fold(project_name or "")
    if re.search(r"\b(?:giai doan\s*\d+|phase\s*\d+|[a-z]?\d{1,3}t)\b", title):
        return False
    tokens = _project_name_tokens(project_name)
    if not tokens:
        return False
    clause = re.split(r"[!?;\n]|(?<!\d)\.(?!\d)", fold(before))[-1]
    marker = re.search(r"\b(?:giai doan\s*\d+|phase\s*\d+)\b", clause)
    if not marker:
        return False
    title_before_marker = clause[: marker.start()]
    phase_to_count = clause[marker.end() :]
    return bool(
        all(
            re.search(rf"\b{re.escape(token)}\b", title_before_marker)
            for token in tokens
        )
        and len(phase_to_count) <= 100
        and re.search(r"\b(?:gom|co|quy mo|tong so|tong cong)\b", phase_to_count)
    )


def _tower_parent_component_count_scope(before: str, project_name: str | None) -> bool:
    """Recognize a child precinct count attached to a parent-project title."""
    tokens = _project_name_tokens(project_name)
    if not tokens:
        return False
    clause = re.split(r"[!?;\n]|(?<!\d)\.(?!\d)", fold(before))[-1]
    child = re.search(r"\b(?:phan khu|zone\s+[a-z0-9]+|khu can ho)\b", clause)
    if not child:
        return False
    after_child = clause[child.end() :]
    return bool(
        re.search(r"\b(?:trong|thuoc|cua)\b", after_child)
        and all(re.search(rf"\b{re.escape(token)}\b", after_child) for token in tokens)
    )


def _target_explicit_apartment_tower_counts(
    description: str | None,
    project_name: str | None,
) -> set[int]:
    if not description:
        return set()
    normalized = fold(description)
    values: set[int] = set()
    for match in _TOWERS.finditer(normalized):
        value = local_number(match["n"], integer=True)
        after = normalized[match.end() : match.end() + 45]
        apartment_label = re.match(r"\s*(?:thap\s+)?(?:can ho|chung cu)\b", after)
        if (
            value is not None
            and apartment_label
            and _target_project_name_anchors_clause(
                normalized[: match.start()], project_name
            )
        ):
            values.add(value)
    return values


def _tower_product_type_count_breakdown(
    claims: list[dict[str, Any]],
    description: str | None,
    project_name: str | None,
) -> tuple[int, int, str] | None:
    """Resolve an apartment-tower subtotal from a complete apartment/office split."""
    if not description:
        return None
    normalized = fold(description)
    apartment_counts: set[int] = set()
    other_counts: set[int] = set()
    for match in _TOWERS.finditer(normalized):
        value = local_number(match["n"], integer=True)
        if value is None:
            continue
        before = normalized[: match.start()]
        if not _target_project_name_anchors_clause(before, project_name):
            continue
        after = normalized[match.end() : match.end() + 65]
        if re.match(r"\s*(?:thap\s+)?(?:can ho|chung cu)\b", after):
            apartment_counts.add(value)
        elif re.match(
            r"\s*(?:thap\s+)?(?:van phong|office|thuong mai|dich vu|khach san)\b",
            after,
        ):
            other_counts.add(value)
    if len(apartment_counts) != 1 or len(other_counts) != 1:
        return None
    apartment_count = next(iter(apartment_counts))
    other_count = next(iter(other_counts))
    inventory_total = apartment_count + other_count
    totals = {
        int(claim["value"])
        for claim in claims
        if isinstance(claim.get("value"), int | float)
        and claim.get("scope") not in {"approximate", "non_apartment_towers"}
        and str(claim.get("source", "")).startswith("scale.")
    }
    if any(
        claim.get("source") == "description"
        and claim.get("scope") == "project_total_explicit"
        and claim.get("value") == inventory_total
        for claim in claims
    ):
        totals.add(inventory_total)
    if totals and totals != {inventory_total}:
        return None
    evidence = "; ".join(
        match.group()
        for match in _TOWERS.finditer(normalized)
        if local_number(match["n"], integer=True) in apartment_counts | other_counts
    )
    return apartment_count, inventory_total, evidence


def _target_project_is_office_only(
    description: str | None, project_name: str | None
) -> bool:
    if not description:
        return False
    normalized = fold(description)
    office = re.compile(
        r"\b(?:la\s+(?:toa nha\s+)?van phong|"
        r"van phong cho thue|office(?: building| tower)?|"
        r"gom.{0,45}(?:toa thap\s+)?van phong)\b"
    )
    apartments = re.compile(r"\b(?:can ho|chung cu|can ho o)\b")
    for sentence_match in re.finditer(r"[^.!?;\n]+", normalized):
        sentence = sentence_match.group()
        if (
            _target_project_name_anchors_clause(sentence, project_name)
            and office.search(sentence)
            and not apartments.search(sentence)
        ):
            return True
    return False


def _scale_units_label_is_apartment_only(scale: dict[str, str] | None) -> bool:
    if not scale:
        return False
    units_label = fold(scale.get("_number_of_units_label", ""))
    return bool(
        re.search(r"\b(?:so can ho|so luong can ho|tong so can ho)\b", units_label)
    )


def _matching_approximate_count_claim(
    field: str,
    value: int | float,
    claims: list[dict[str, Any]],
    description: str | None,
    project_name: str | None,
) -> bool:
    count_pattern = _TOWERS if field == "num_towers" else _UNITS
    for claim in claims:
        if claim.get("value") != value:
            continue
        raw = fold(str(claim.get("raw", "")))
        if not any(
            local_number(match["n"], integer=True) == value
            and _is_approximate_count(raw, match.start())
            for match in count_pattern.finditer(raw)
        ):
            continue
        if claim.get("source") != "description":
            return True
        if _description_claim_targets_project(claim, description, project_name):
            return True
        if any(
            local_number(match["n"], integer=True) == value
            and match.group().endswith("can ho")
            for match in _UNITS.finditer(fold(raw))
        ):
            # A source description that calls the same apartment count "more
            # than" or "about" cannot support an exact structured total.
            return True
    return False


def _component_unit_breakdown_mismatch(
    description: str | None,
    total: int | float,
) -> bool:
    if not description:
        return False
    normalized = fold(description)
    by_component: dict[str, set[int]] = defaultdict(set)
    for match in _NAMED_COMPONENT_UNITS.finditer(normalized):
        if _count_is_phase_scoped(normalized, match.start()):
            continue
        value = local_number(match["n"], integer=True)
        if value is None:
            continue
        by_component[re.sub(r"\s+", " ", match["name"]).strip()].add(value)
    for match in _NAMED_CLUSTER_UNITS.finditer(normalized):
        if _count_is_phase_scoped(normalized, match.start()):
            continue
        value = local_number(match["n"], integer=True)
        if value is None:
            continue
        by_component[f"cluster {match['name'].replace(' ', '')}"].add(value)
    if len(by_component) < 2:
        return False
    if any(len(values) > 1 for values in by_component.values()):
        return True
    subtotal = sum(next(iter(values)) for values in by_component.values())
    # Unit counts are exact integers; even a small mismatch means the source
    # supplies incompatible project totals.
    return float(subtotal) != float(total)


def _unit_inventory_breakdown_mismatch(
    description: str | None, total: int | float
) -> bool:
    """Reject headline unit counts that disagree with explicit product inventories."""
    if not description:
        return False
    normalized = fold(description)
    if _apartment_bedroom_subtotals_sum_to_total(normalized, total):
        return False
    for match in _UNITS.finditer(normalized):
        if local_number(match["n"], integer=True) == total and (
            _count_has_mixed_unit_breakdown(normalized[match.end() : match.end() + 220])
        ):
            return True

    inventory_anchor = re.compile(
        r"\b(?:trong do|loai hinh san pham sau|so luong san pham|" r"so luong can ho)\b"
    )
    direct_type_count = re.compile(
        rf"(?P<n>{_NUMBER})\s+can(?:\s+ho)?\s+"
        r"(?P<kind>tieu chuan|penthouse|pool villa|shophouse|shop house|"
        r"villa|biet thu)\b"
    )
    named_type_count = re.compile(
        rf"(?P<kind>studio|[1-3]\s*ngu(?:\s*\(\s*\+\s*\))?|"
        r"penthouse|pool\s+villa|shophouse|shop\s+house|villa|biet\s+thu)"
        rf"[^+\n]{{0,140}}?\bco\s+(?P<n>{_NUMBER})\s+can\b"
    )
    non_apartment_kind = re.compile(
        r"\b(?:pool\s+villa|shophouse|shop\s+house|villa|biet\s+thu)\b"
    )
    for anchor in inventory_anchor.finditer(normalized):
        window = normalized[anchor.start() : anchor.start() + 1000]
        counts: dict[str, set[int]] = defaultdict(set)
        for pattern in (direct_type_count, named_type_count):
            for match in pattern.finditer(window):
                value = local_number(match["n"], integer=True)
                if value is not None:
                    kind = re.sub(r"\s+", " ", match["kind"]).strip()
                    counts[kind].add(value)
        if len(counts) < 3 or any(len(values) != 1 for values in counts.values()):
            continue
        subtotal = sum(next(iter(values)) for values in counts.values())
        total_is_nearby = any(
            local_number(match["n"], integer=True) == total
            for match in _UNITS.finditer(
                normalized[max(0, anchor.start() - 180) : anchor.start() + 100]
            )
        )
        if total_is_nearby and (subtotal != total or non_apartment_kind.search(window)):
            return True
        if subtotal == total and non_apartment_kind.search(window):
            return True

    tower_heading = re.compile(
        r"\b(?:toa|thap|block)\s+(?P<name>[a-z][a-z0-9-]{1,24})"
        r"(?:\s*\([^)]{0,35}\))?\s*:"
    )
    headings = list(tower_heading.finditer(normalized))
    apartment_subtotal = 0
    other_subtotal = 0
    mixed_towers = 0
    for index, heading in enumerate(headings):
        end = (
            headings[index + 1].start()
            if index + 1 < len(headings)
            else heading.end() + 260
        )
        section = normalized[heading.end() : min(end, heading.end() + 300)]
        apartments = [
            local_number(match["n"], integer=True)
            for match in re.finditer(rf"(?P<n>{_NUMBER})\s+can\s+ho\b", section)
        ]
        other_units = [
            local_number(match["n"], integer=True)
            for match in re.finditer(
                rf"(?P<n>{_NUMBER})\s+can\s+(?:shophouse|shop\s+house|"
                r"villa|biet\s+thu)\b",
                section,
            )
        ]
        apartments = [value for value in apartments if value is not None]
        other_units = [value for value in other_units if value is not None]
        if apartments and other_units:
            mixed_towers += 1
            apartment_subtotal += sum(apartments)
            other_subtotal += sum(other_units)
    return bool(
        mixed_towers >= 2
        and other_subtotal > 0
        and apartment_subtotal + other_subtotal == total
    )


def _apartment_bedroom_subtotals_sum_to_total(
    normalized_description: str, total: int | float
) -> bool:
    """Check whether bedroom-specific apartment counts sum to the stated total."""
    subtype_count = re.compile(
        rf"\bcan(?:\s+ho)?\s*(?P<kind>[1-3]\s*phong ngu(?:\s*\+\s*1)?)"
        rf"\s*\(\s*(?P<n>{_NUMBER})\s+can(?:\s+ho)?\s*\)"
    )
    by_type: dict[str, set[int]] = defaultdict(set)
    for match in subtype_count.finditer(normalized_description):
        count = local_number(match["n"], integer=True)
        if count is not None:
            kind = re.sub(r"\s+", " ", match["kind"]).strip()
            by_type[kind].add(count)
    return bool(
        len(by_type) >= 2
        and all(len(values) == 1 for values in by_type.values())
        and sum(next(iter(values)) for values in by_type.values()) == total
    )


def _target_project_unit_count_conflict(
    description: str | None, total: int | float, project_name: str | None
) -> bool:
    """Find a distinct unit count explicitly attached to this project in its text."""
    if not description or not project_name:
        return False
    normalized = fold(description)
    boundary = re.compile(r"[!?;\n]|(?<!\d)\.(?!\d)")
    for match in _UNITS.finditer(normalized):
        count = local_number(match["n"], integer=True)
        if count is None or count == total:
            continue
        if _is_approximate_count(normalized, match.start()):
            continue
        before = normalized[max(0, match.start() - 260) : match.start()]
        after = normalized[match.end() : match.end() + 150]
        if _is_floor_density_count(normalized, match.start(), match.end()):
            continue
        if re.match(
            r"\s*(?:nha pho|nha lien ke|biet thu|shophouse|shop house|villa|"
            r"officetel|condotel|phong khach san)\b",
            after,
        ):
            continue
        if _per_component_units(before, after, project_name):
            continue
        if _unit_count_is_subtotal(normalized, match, count, project_name):
            continue
        if _NON_APARTMENT_UNIT_TYPE.search(before[-100:] + " " + after[:100]):
            if re.search(r"\b(?:gom|bao gom|trong do|co cau)\b", before[-180:]):
                continue
        sentence_start = max(
            (item.end() for item in boundary.finditer(normalized, 0, match.start())),
            default=0,
        )
        sentence_before = normalized[
            max(sentence_start, match.start() - 260) : match.start()
        ]
        sentence_is_target = _target_project_name_anchors_clause(
            sentence_before, project_name
        ) or _target_project_context(sentence_before, project_name)
        if not sentence_is_target:
            previous_start = max(
                (
                    item.end()
                    for item in boundary.finditer(
                        normalized,
                        max(0, sentence_start - 260),
                        sentence_start,
                    )
                ),
                default=max(0, sentence_start - 260),
            )
            previous = normalized[previous_start:sentence_start]
            current_end = boundary.search(normalized, match.end())
            current = normalized[
                sentence_start : current_end.start() if current_end else len(normalized)
            ]
            sentence_is_target = _target_project_name_anchors_clause(
                previous, project_name
            ) and not _sentence_has_other_named_project(current, project_name)
        if sentence_is_target:
            return True
    return False


def _is_floor_density_count(text: str, start: int, end: int) -> bool:
    """Whether a unit count describes density per floor rather than inventory."""
    before = text[max(0, start - 100) : start]
    after = text[end : end + 40]
    return bool(
        re.match(r"\s*/\s*(?:san|tang)\b", after)
        or re.search(r"\bmat do\b[^.!?;]{0,80}$", before)
    )


def _is_approximate_count(text: str, start: int) -> bool:
    """Whether an approximation word directly qualifies this count."""
    before = text[max(0, start - 32) : start]
    return bool(re.search(r"\b(?:khoang|gan|hon|tren|duoi|xap xi)\s*$", before))


def _tower_count_is_floor_plan_label(text: str, start: int, end: int) -> bool:
    """Exclude floor-plan headings such as `mat bang tang 4-9-18 Block A`."""
    before = text[max(0, start - 90) : start]
    matched = text[start:end]
    if not re.match(r"\s*\d{1,3}\s+(?:block|toa)\b", matched):
        return False
    floor_range_before_count = bool(
        re.search(
            r"\bmat bang\b[^.!?;\n]{0,55}\btang\s+"
            r"\d{1,3}(?:\s*[-,]\s*\d{1,3})*\s*[-,]\s*$",
            before,
        )
        or re.search(r"\btang\s+\d{1,3}\s*[-,]\s*$", before)
    )
    floor_label_before_count = bool(
        re.search(r"\bmat bang\b[^.!?;\n]{0,45}\btang\s*$", before)
    )
    return floor_range_before_count or floor_label_before_count


def _count_is_phase_scoped(text: str, position: int) -> bool:
    """Whether a count follows a phase/zone cue in its current sentence or line."""
    prefix = text[max(0, position - 320) : position]
    boundaries = list(re.finditer(r"[!?;\n]|(?<!\d)\.(?!\d)", prefix))
    clause = prefix[boundaries[-1].end() :] if boundaries else prefix
    return bool(re.search(r"\b(?:giai doan\s*\d+|phase\s*\d+|phan khu)\b", clause))


def _apartment_count_pair_mismatch(description: str | None, total: int | float) -> bool:
    """Detect an explicitly linked apartment-type tally that conflicts with total."""
    if not description:
        return False
    normalized = fold(description)
    total_is_explicit = any(
        local_number(match["n"], integer=True) == total
        and re.search(
            r"\b(?:tong so|tong cong|so luong|cung cap|cung ung|quy mo)\b",
            normalized[max(0, match.start() - 90) : match.start()],
        )
        for match in _UNITS.finditer(normalized)
    )
    if not total_is_explicit:
        return False
    linked_counts = re.compile(
        rf"(?P<first>{_NUMBER})\s+can ho[\s\S]{{0,100}}?"
        rf"\b(?:cung|va)\s+(?P<second>{_NUMBER})\s+can ho\b"
    )
    for match in linked_counts.finditer(normalized):
        if _count_is_phase_scoped(normalized, match.start()):
            continue
        first = local_number(match["first"], integer=True)
        second = local_number(match["second"], integer=True)
        if first is not None and second is not None and first + second != total:
            return True
    return False


def _apartment_component_count_mismatch(
    description: str | None, total: int | float
) -> bool:
    """Reject a project total that conflicts with explicit apartment subcounts."""
    if not description:
        return False
    normalized = fold(description)

    inventory_headings = re.finditer(
        r"\bso luong\s+(?:san pham|can ho)\s*[:\-]?", normalized
    )
    for heading in inventory_headings:
        if _count_is_phase_scoped(normalized, heading.start()):
            continue
        section = normalized[heading.end() : heading.end() + 500]
        subtype_counts: dict[str, set[int]] = defaultdict(set)
        for match in re.finditer(
            rf"(?P<n>{_NUMBER})\s+can ho\s+"
            r"(?P<subtype>thuong mai|tai dinh cu|nha o xa hoi|du lich|luu tru)\b",
            section,
        ):
            if _count_is_phase_scoped(normalized, match.start()):
                continue
            value = local_number(match["n"], integer=True)
            if value is not None:
                subtype_counts[match["subtype"]].add(value)
        subtype_values = [
            next(iter(values)) for values in subtype_counts.values() if len(values) == 1
        ]
        if (
            len(subtype_values) >= 2
            and len(subtype_values) == len(subtype_counts)
            and sum(subtype_values) != float(total)
        ):
            return True

    blocks = list(re.finditer(r"\b(?:block|khoi)\s+(?P<id>[a-z0-9]+)\b", normalized))
    if blocks and not any(
        _count_is_phase_scoped(normalized, block.start()) for block in blocks
    ):
        block_counts: dict[str, set[int]] = defaultdict(set)
        for index, block in enumerate(blocks):
            next_start = (
                blocks[index + 1].start()
                if index + 1 < len(blocks)
                else len(normalized)
            )
            section_end = min(next_start, block.end() + 220)
            section = normalized[block.end() : section_end]
            count = re.search(
                rf"\b(?:so can ho|so luong can ho)\s*[:\-]?\s*(?P<n>{_NUMBER})\b",
                section,
            )
            if count:
                value = local_number(count["n"], integer=True)
                if value is not None:
                    block_counts[block["id"]].add(value)
        if len(block_counts) >= 2 and all(
            len(values) == 1 for values in block_counts.values()
        ):
            subtotal = sum(next(iter(values)) for values in block_counts.values())
            if float(subtotal) != float(total):
                return True
    return False


def _mixed_unit_total_in_description(
    description: str | None,
    total: int | float,
    *,
    normalized: str | None = None,
    apartment_count_label: bool = False,
) -> bool:
    if not description:
        return False
    normalized = normalized if normalized is not None else fold(description)
    if _apartment_bedroom_subtotals_sum_to_total(normalized, total):
        return False
    count_pattern = re.compile(rf"(?P<n>{_NUMBER})\s*(?:can ho|can|san pham)\b")
    non_apartment = _NON_APARTMENT_UNIT_TYPE
    for match in count_pattern.finditer(normalized):
        value = local_number(match["n"], integer=True)
        if value != total:
            continue
        local_before = normalized[max(0, match.start() - 180) : match.end()]
        local_after = _before_additive_boundary(
            normalized[match.end() : match.end() + 220]
        )
        local = local_before + local_after
        matched_unit = normalized[match.start() : match.end()]
        immediate_after = _before_additive_boundary(
            normalized[match.end() : match.end() + 75]
        )
        explicit_apartment_cue = _explicit_apartment_count_label(
            normalized[max(0, match.start() - 90) : match.start()]
        )
        mixed_breakdown = _count_has_mixed_unit_breakdown(immediate_after)
        if (
            (apartment_count_label or explicit_apartment_cue)
            and matched_unit.endswith(" can")
            and not mixed_breakdown
        ):
            continue
        if matched_unit.endswith("can ho") and re.match(
            r"\s*(?:va|kem|cong)\s+\d+\s*(?:penthouse|sky villa)\b",
            immediate_after,
        ):
            return True
        explicitly_apartment_only = matched_unit.endswith("can ho") and not re.match(
            r"\s*(?:va|,)\s*(?:shophouse|shop house|officetel|condotel|"
            r"can ho luu tru|phong khach san|penthouse|sky villa|"
            r"van phong(?: lam viec)? ket hop luu tru|van phong luu tru)\b",
            immediate_after,
        )
        per_tower_mixed_breakdown = bool(
            re.search(r"\bmoi\s+toa\b", local) and non_apartment.search(local)
        )
        if (
            explicitly_apartment_only
            and not per_tower_mixed_breakdown
            and not mixed_breakdown
            and not _has_unquantified_officetel_floor_type(local)
            and not re.search(
                r"\bvan phong(?: lam viec)? ket hop luu tru|van phong luu tru\b",
                local,
            )
        ):
            continue
        if (
            re.search(r"\bcan ho\b", local)
            and non_apartment.search(local)
            and re.search(
                r"\b(?:tong so|tong cong|so luong|cung cap|cung ung|quy mo|"
                r"gom|bao gom)\b",
                local,
            )
        ):
            return True
    return False


def _conflicting_project_land_area_claim(
    description: str | None,
    total: int | float,
    project_name: str | None,
    *,
    normalized: str | None = None,
) -> bool:
    if not description:
        return False
    normalized = normalized if normalized is not None else fold(description)
    project_tokens = [
        token for token in _project_name_tokens(project_name) if len(token) >= 3
    ]
    for match in _AREA.finditer(normalized):
        amount = local_number(match["n"])
        if amount is None:
            continue
        candidate = float(amount) * (10_000 if match["unit"] == "ha" else 1)
        if abs(candidate - float(total)) <= 1:
            continue
        before = normalized[max(0, match.start() - 90) : match.start()]
        after = normalized[match.end() : match.end() + 70]
        approximate = bool(
            re.search(r"\b(?:khoang|gan|hon|tren|duoi|xap xi)\s*$", before)
        )
        if approximate and abs(candidate - float(total)) <= abs(float(total)) * 0.01:
            continue
        if _land_component_context(before, after):
            continue
        if not re.search(
            r"\b(?:quy mo|tong dien tich|dien tich du an|quy dat|khu dat|"
            r"dien tich khu dat|dien tich dat hien trang)\b",
            before,
        ):
            continue
        sentence_boundary = re.compile(r"[!?;\n]|(?<!\d)\.(?!\d)")
        sentence_start = max(
            (
                item.end()
                for item in sentence_boundary.finditer(normalized, 0, match.start())
            ),
            default=0,
        )
        next_boundary = sentence_boundary.search(normalized, match.end())
        sentence_end = next_boundary.start() if next_boundary else len(normalized)
        sentence = normalized[sentence_start:sentence_end]
        matching_in_sentence = all(
            re.search(rf"\b{re.escape(token)}\b", sentence) for token in project_tokens
        )
        if not matching_in_sentence:
            # A labelled neighboring project starts a new scope. Generic lines
            # such as "Tổng diện tích: ..." may still inherit the preceding
            # target-project heading when no new project is introduced.
            if re.search(r"\b(?:du an|khu do thi|chung cu|toa nha)\b", sentence):
                continue
            previous_context = normalized[max(0, sentence_start - 220) : sentence_start]
            previous_sentences = [
                item.strip()
                for item in sentence_boundary.split(previous_context)
                if item.strip()
            ]
            previous_sentence = previous_sentences[-1] if previous_sentences else ""
            if not all(
                re.search(rf"\b{re.escape(token)}\b", previous_sentence)
                for token in project_tokens
            ):
                continue
        if not project_tokens:
            continue
        return True
    return False


def _land_claim_has_local_plot_label(claim: dict[str, Any]) -> bool:
    """Check a land label beside the exact area value, not elsewhere in a snippet."""
    value = claim.get("value")
    if not isinstance(value, int | float):
        return False
    raw = fold(claim.get("raw", ""))
    for match in _AREA.finditer(raw):
        amount = local_number(match["n"])
        if amount is None:
            continue
        area = float(amount) * (10_000 if match["unit"] == "ha" else 1)
        if abs(area - float(value)) > 1:
            continue
        sentence_start = max(
            (
                boundary.end()
                for boundary in re.finditer(
                    r"[!?;\n]|(?<!\d)\.(?!\d)", raw[: match.start()]
                )
            ),
            default=max(0, match.start() - 75),
        )
        before = raw[max(sentence_start, match.start() - 75) : match.start()]
        if re.search(r"\bdien tich (?:khu )?dat(?: hien trang| xay dung)?\b", before):
            return True
    return False


def _land_area_phase_precision_conflict(
    claims: list[dict[str, Any]], total: int | float
) -> bool:
    """A near-equal phase figure still makes a rounded project area uncertain."""
    return any(
        claim.get("source") == "description"
        and claim.get("scope") == "component_or_phase"
        and isinstance(claim.get("value"), int | float)
        and claim["value"] != total
        and abs(float(claim["value"]) - float(total))
        <= max(abs(float(total)) * 0.02, 1)
        for claim in claims
    )


def _conflicting_project_land_claims(
    claims: list[dict[str, Any]],
    total: int | float,
    description: str | None,
    project_name: str | None,
) -> bool:
    """Detect differing land values explicitly labelled as project/site area."""
    project_land_label = re.compile(
        r"\b(?:quy mo du an|tong dien tich du an|dien tich du an|"
        r"tong dien tich dat|dien tich (?:khu )?dat|quy dat|khu dat)\b"
    )
    excluded = re.compile(
        r"\b(?:dien tich san|san xay dung|dien tich xay dung|dien tich can ho|"
        r"dien tich su dung|dat cay xanh|dat mat nuoc|dat giao thong)\b"
    )
    for claim in claims:
        value = claim.get("value")
        if (
            claim.get("source") != "description"
            or not isinstance(value, int | float)
            or value == total
        ):
            continue
        if (
            claim.get("scope") == "approximate"
            and abs(float(value) - float(total)) <= abs(float(total)) * 0.01
        ):
            continue
        raw = fold(str(claim.get("raw", "")))
        target_claim = _description_claim_targets_project(
            claim, description, project_name
        )
        if not target_claim and description and project_name:
            source_excerpt = str(claim.get("raw", ""))
            position = description.find(source_excerpt) if source_excerpt else -1
            if position >= 0:
                nearby = description[
                    max(0, position - 420) : position + len(source_excerpt)
                ]
                folded_nearby = fold(nearby)
                title_tokens = _project_name_tokens(project_name)
                target_claim = bool(title_tokens) and all(
                    re.search(rf"\b{re.escape(token)}\b", folded_nearby)
                    for token in title_tokens
                )
        if (
            project_land_label.search(raw)
            and not excluded.search(raw)
            and target_claim
            and not _sentence_has_other_named_project(
                str(claim.get("raw", "")), project_name
            )
        ):
            return True
    return False


def _project_address_identity_conflict(
    description: str | None, project_name: str | None
) -> bool:
    """Catch a page whose title and body identify different project addresses."""
    if not description or not project_name:
        return False
    address = re.compile(
        r"\b(?P<number>\d{1,4})\s+(?P<street>(?:le|duong|pho|ngo)\s+"
        r"[a-z0-9]+(?:\s+(?!(?:la|duoc|nam|thuoc|tai|voi|tren|o|co)\b)"
        r"[a-z0-9]+){0,4})\b"
    )
    folded_name = fold(project_name)
    folded_description = fold(description)
    title_addresses = list(address.finditer(folded_name))
    body_addresses = list(address.finditer(folded_description))
    for title_address in title_addresses:
        street = re.sub(r"\s+", " ", title_address["street"])
        name_prefix = folded_name[: title_address.start()].strip()
        name_tokens = [
            token
            for token in re.findall(r"[a-z0-9]+", name_prefix)
            if len(token) >= 4 and token not in _GENERIC_PROJECT_NAME_WORDS
        ]
        if not name_tokens:
            continue
        name_pattern = r"\s+".join(re.escape(token) for token in name_tokens)
        direct_project_address = re.compile(
            rf"\b{name_pattern}\b" r"(?:\s+[a-z0-9]+){0,2}\s*$"
        )
        for body_address in body_addresses:
            if (
                re.sub(r"\s+", " ", body_address["street"]) != street
                or body_address["number"] == title_address["number"]
            ):
                continue
            before = folded_description[
                max(0, body_address.start() - 90) : body_address.start()
            ]
            if re.search(
                r"\b(?:truong hoc|benh vien|cho|sieu thi|nha hat|san bay|"
                r"cach|gan|ke ben)\b.{0,70}$",
                before,
            ):
                continue
            if direct_project_address.search(before):
                return True
    return False


def _unit_count_is_subtotal(
    normalized: str,
    match: re.Match[str],
    value: int,
    project_name: str | None = None,
) -> bool:
    """Avoid promoting one listed apartment type as the project total."""
    before = normalized[max(0, match.start() - 130) : match.start()]
    after = normalized[match.end() : match.end() + 220]
    local = before + " " + after
    current_is_apartment = normalized[match.start() : match.end()].endswith("can ho")

    phase_context = normalized[max(0, match.start() - 350) : match.end() + 220]
    phase_marker = re.search(
        r"\b(?:giai doan\s*\d+|phan khu|zone\s+[a-z0-9]+)\b",
        phase_context,
    )
    if phase_marker:
        name_after_marker = phase_context[phase_marker.end() :]
        title_tokens = _project_name_tokens(project_name)
        name_before_marker = phase_context[max(0, phase_marker.start() - 180) :]

        def title_is_near(context: str) -> bool:
            return bool(title_tokens) and all(
                re.search(rf"\b{re.escape(token)}\b", context) for token in title_tokens
            )

        if not title_is_near(name_after_marker[:180]) and not title_is_near(
            name_before_marker
        ):
            return True

    if current_is_apartment and re.search(
        r"\b(?:so can nha|can nha o|can nha lien ke)\b", after[:190]
    ):
        return True
    if current_is_apartment and all(
        term in local for term in ("can ho thuong mai", "can ho tai dinh cu")
    ):
        return True
    if current_is_apartment and re.match(
        r"\s*(?:va|kem)\s+(?:shophouse|officetel)\b", after[:80]
    ):
        return True

    nearby_start = max(0, match.start() - 180)
    nearby_end = min(len(normalized), match.end() + 220)
    nearby = normalized[nearby_start:nearby_end]
    nearby_match_start = match.start() - nearby_start
    other_apartment_counts = []
    for other in _UNITS.finditer(nearby):
        if other.start() <= nearby_match_start < other.end():
            continue
        if other.group().endswith("can ho"):
            other_value = local_number(other["n"], integer=True)
            if other_value is not None:
                other_apartment_counts.append(other_value)
    other_apartment_counts = [
        count for count in other_apartment_counts if count is not None
    ]
    has_list_cue = bool(
        re.search(r"\b(?:gom|bao gom|san pham bao gom|trong do)\b", nearby)
    )
    if current_is_apartment and other_apartment_counts and has_list_cue:
        distinct_counts = list(dict.fromkeys(other_apartment_counts))
        if sum(distinct_counts) != value:
            return True
    if re.search(r"\b(?:mot|1)\s+khu\b.{0,35}\b(?:gom|co)\s*$", before[-100:]):
        return True
    return False


def _unit_count_exceeds_floor_capacity(
    value: int | float,
    description: str | None,
    num_towers: int | float | None,
) -> bool:
    if not description or not isinstance(num_towers, int | float):
        return False
    tower_count = int(num_towers)
    if tower_count < 1:
        return False

    normalized = fold(description)
    floor_counts = [
        int(match["n"])
        for match in _FLOORS.finditer(normalized)
        if not re.match(r"\s*(?:ham|tum|ap mai|mai)\b", normalized[match.end() :])
    ]
    floor_counts.extend(
        int(match["hi"])
        for match in _FLOOR_RANGE.finditer(normalized)
        if not re.match(r"\s*(?:ham|tum|ap mai|mai)\b", normalized[match.end() :])
    )
    units_per_floor = [
        count
        for pattern in _UNITS_PER_FLOOR_PATTERNS
        for match in pattern.finditer(normalized)
        if not re.search(
            r"\b(?:tu|tren|hon|khoang|gan|xap xi|it nhat|toi thieu|trung binh)\s*$",
            normalized[max(0, match.start() - 32) : match.start()],
        )
        if (count := local_number(match["n"], integer=True)) is not None
    ]
    if not floor_counts or not units_per_floor:
        return False

    maximum_capacity = max(floor_counts) * max(units_per_floor) * tower_count
    return float(value) > maximum_capacity


def _unit_total_conflicts_with_floor_schedule(
    total: int | float,
    description: str | None,
    num_towers: int | float | None,
    project_name: str | None,
) -> bool:
    """Flag a headline total that disagrees with a near-complete floor schedule."""
    if (
        not description
        or not isinstance(num_towers, int | float)
        or int(num_towers) < 1
        or not project_name
    ):
        return False
    normalized = fold(description)
    floor_range = re.compile(
        r"\b(?:tu\s+)?tang\s*(?P<lo>\d{1,3})\s*(?:den|toi|-)\s*"
        r"(?:tang\s*)?(?P<hi>\d{1,3})\b"
    )
    density = re.compile(
        r"\bmoi\s+(?:san|tang)(?:\s+(?:co|bo\s+tri|duoc\s+bo\s+tri)){0,2}"
        r"\s*(?P<per_floor>\d{1,3})\s+can(?:\s+ho)?\b|"
        r"\b(?P<per_surface>\d{1,3})\s+can(?:\s+ho)?\s*/\s*san\b"
    )
    ranges = list(floor_range.finditer(normalized))
    schedule: list[tuple[int, int, int]] = []
    for index, match in enumerate(ranges):
        next_range = (
            ranges[index + 1].start()
            if index + 1 < len(ranges)
            else min(len(normalized), match.end() + 240)
        )
        tail = normalized[match.end() : min(next_range, match.end() + 240)]
        density_match = density.search(tail)
        if not density_match:
            continue
        low = int(match["lo"])
        high = int(match["hi"])
        per_floor = int(density_match["per_floor"] or density_match["per_surface"])
        if low <= high and per_floor > 0:
            schedule.append((low, high, per_floor))
    schedule.sort()
    if len(schedule) < 2:
        return False
    for previous, current in zip(schedule, schedule[1:], strict=False):
        if current[0] <= previous[1]:
            return False
    highest_floor = max(high for _, high, _ in schedule)
    covered_floors = sum(high - low + 1 for low, high, _ in schedule)
    if highest_floor < 10 or covered_floors / highest_floor < 0.7:
        return False
    title_tokens = [
        token for token in _project_name_tokens(project_name) if len(token) >= 5
    ]
    if not title_tokens:
        return False
    first_range = next(
        match
        for match in ranges
        if any(
            band[0] == int(match["lo"]) and band[1] == int(match["hi"])
            for band in schedule
        )
    )
    local_before = normalized[max(0, first_range.start() - 500) : first_range.start()]
    if not any(
        re.search(rf"\b{re.escape(token)}\b", local_before) for token in title_tokens
    ):
        return False
    scheduled_total = sum(
        (high - low + 1) * per_floor for low, high, per_floor in schedule
    ) * int(num_towers)
    relative_difference = abs(float(total) - scheduled_total) / max(
        abs(float(total)), scheduled_total, 1
    )
    return relative_difference > 0.05


def _description_unit_components_sum_to_total(
    claims: list[dict[str, Any]], total: int | float
) -> bool:
    """Whether distinct apartment subtotals in the description add to a total."""
    component_values: set[int] = set()
    for claim in claims:
        value = claim.get("value")
        if (
            claim.get("source") != "description"
            or claim.get("scope") not in {"per_component", "project_unknown"}
            or not isinstance(value, int | float)
            or value == total
        ):
            continue
        raw = fold(str(claim.get("raw", "")))
        for match in _UNITS.finditer(raw):
            if local_number(match["n"], integer=True) != value:
                continue
            if _is_floor_density_count(raw, match.start(), match.end()):
                continue
            before = raw[max(0, match.start() - 45) : match.start()]
            after = raw[match.end() : match.end() + 45]
            if re.match(r"\s*shop(?:house)?\b", after) or (
                _NON_APARTMENT_UNIT_TYPE.match(after.lstrip())
                or re.search(
                    r"\b(?:shop(?:house)?|shop house|officetel|condotel|villa|"
                    r"biet thu)\s*$",
                    before,
                )
            ):
                continue
            component_values.add(int(value))
            break
    return len(component_values) >= 2 and sum(component_values) == total


def _explicit_land_context(before: str, after: str) -> bool:
    local = before[-38:] + " " + after[:32]
    return bool(
        re.search(
            r"(?:dien tich\s+(?:khu\s+)?dat|quy\s+dat|quy mo dat|"
            r"dat quy hoach|tren khu dat|tren quy dat|khu dat|khuon vien)",
            local,
        )
    )


def _land_component_context(before: str, after: str) -> bool:
    sentence_boundary = re.compile(r"[!?;\n]|(?<!\d)\.(?!\d)")
    before_local = sentence_boundary.split(before)[-1][-260:]
    after_local = sentence_boundary.split(after, maxsplit=1)[0][:180]
    after_local = after_local[:48]
    allocation_local = (
        before_local
        if re.match(r"\s*[,;:]?\s*trong do\b", after_local)
        else before_local + " " + after_local
    )
    return bool(
        re.search(
            r"\bdanh\b.{0,85}\b(?:cho|de)\b.{0,55}\b(?:canh quan|tien ich|"
            r"cay xanh|giao thong|mat nuoc|cong vien|sinh hoat cong dong|cong trinh)\b",
            allocation_local,
        )
        or re.search(
            r"\b(?:dien tich san|dien tich xay dung|dien tich tang ham|"
            r"dien tich sinh hoat cong dong|sinh hoat cong dong)\b",
            before[-55:],
        )
        or re.search(
            r"\b(?:dat o|dat hon hop|dat giao thong|dat cay xanh|dat bai do xe|"
            r"dat san golf|dat golf|dat mat nuoc|dat cong cong|"
            r"dat cong trinh cong cong)\b",
            before[-48:],
        )
        or re.search(
            r"\b(?:khu|cong trinh)?\s*truong hoc\b",
            allocation_local,
        )
    )


def _approximate_area(before: str) -> bool:
    return bool(re.search(r"\b(?:khoang|gan|hon|tren|duoi|xap xi)\s*$", before[-24:]))


def _area_range_context(normalized: str, match: re.Match[str]) -> bool:
    local = normalized[max(0, match.start() - 60) : match.end() + 80]
    return bool(
        re.search(
            rf"\b(?:dao dong(?: tu)?|tu)\s*{_NUMBER}\s*"
            rf"(?:-|den|toi|–)\s*{_NUMBER}\s*m2\b",
            local,
        )
    )


def _land_breakdown_mismatch(
    description: str | None, total: int | float, project_name: str | None
) -> bool:
    if not description:
        return False
    normalized, source_offsets = _fold_with_offsets(description)
    for total_match in _AREA.finditer(normalized):
        amount = local_number(total_match["n"])
        if amount is None:
            continue
        candidate_total = float(amount) * (10_000 if total_match["unit"] == "ha" else 1)
        if abs(candidate_total - float(total)) > 1:
            continue
        tail = normalized[total_match.end() : total_match.end() + 700]
        if not re.search(r"\btrong do\b", tail[:16]):
            continue
        title_tokens = _project_name_tokens(project_name)
        raw_tail_start = source_offsets[total_match.end() - 1] + 1
        raw_tail = description[raw_tail_start : raw_tail_start + 850]
        competing_project = re.compile(
            r"(?m)(?:^|[.!?;\n])\s*(?:(?i:du an|dự án|khu do thi|khu đô thị|"
            r"chung cu|chung cư|toa nha|tòa nhà)\s+)?"
            r"(?P<name>(?:[A-ZĐÀ-Ỹ][\w'-]*\s+){1,5}[A-ZĐÀ-Ỹ][\w'-]*)"
            r"\s+(?=(?i:co|có|gom|gồm|quy mo|quy mô|dat|đạt|duoc|được|"
            r"la|là|toa lac|tọa lạc)\b)"
        )
        for project_match in competing_project.finditer(raw_tail):
            candidate_tokens = _project_name_tokens(project_match["name"])
            if len(candidate_tokens) < 2:
                continue
            if title_tokens and all(
                token in candidate_tokens for token in title_tokens
            ):
                continue
            folded_cut = len(fold(raw_tail[: project_match.start()]))
            tail = tail[:folded_cut]
            break
        parts: list[float] = []
        for part in _AREA.finditer(tail):
            before = tail[max(0, part.start() - 48) : part.start()]
            if not re.search(
                r"\b(?:dien tich dat (?:o|hon hop|giao thong|cay xanh|bai do xe)|"
                r"dat (?:o|hon hop|giao thong|cay xanh|bai do xe))\b",
                before,
            ):
                continue
            part_amount = local_number(part["n"])
            if part_amount is not None:
                parts.append(
                    float(part_amount) * (10_000 if part["unit"] == "ha" else 1)
                )
        if len(parts) >= 3:
            subtotal = sum(parts)
            if abs(subtotal - float(total)) / max(float(total), 1.0) > 0.01:
                return True
    return False


def _parent_project_land_area_context(before: str, project_name: str | None) -> bool:
    """Identify a parent masterplan land figure attached to a child project."""
    if not project_name:
        return False
    sentence = re.split(r"[!?;\n]|(?<!\d)\.(?!\d)", before)[-1]
    title_tokens = _project_name_tokens(project_name)
    if not title_tokens:
        return False
    title_spans = [
        match
        for token in title_tokens
        if (match := re.search(rf"\b{re.escape(token)}\b", sentence))
    ]
    if len(title_spans) != len(title_tokens):
        return False
    title_end = max(match.end() for match in title_spans)
    parent = _PARENT_AREA_CONTEXT.search(sentence, title_end)
    if not parent:
        return False
    land_cue = re.search(
        r"\b(?:quy dat|dien tich (?:khu )?dat|khu dat|khuon vien)\b",
        sentence[parent.end() :],
    )
    if not land_cue:
        return False
    after_land_cue = sentence[parent.end() + land_cue.end() :]
    owner = re.search(
        r"\b(?:rieng\s+cua|cua(?:\s+du an|\s+cong trinh)?)\b",
        after_land_cue,
    )
    if owner:
        owner_context = after_land_cue[owner.end() :]
        if all(
            re.search(rf"\b{re.escape(token)}\b", owner_context)
            for token in title_tokens
        ):
            return False
    return True


def _claim(
    value: int | float | str,
    *,
    raw: str,
    source: str,
    rule_id: str,
    scope: str = "project_unknown",
    temporal_status: str | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "value": value,
        "raw": raw,
        "source": source,
        "rule_id": rule_id,
        "scope": scope,
    }
    if temporal_status is not None:
        item["temporal_status"] = temporal_status
    return item


def _numeric_claims(
    field: str,
    text: str,
    source: str,
    *,
    structured: bool,
    project_name: str | None = None,
) -> list[dict[str, Any]]:
    normalized, offsets = _fold_with_offsets(text)
    claims: list[dict[str, Any]] = []

    def snippet(match: re.Match[str]) -> str:
        start = max(0, match.start() - 55)
        end = min(len(offsets), match.end() + 55)
        return text[offsets[start] : offsets[end - 1] + 1]

    if field == "num_towers":
        for match in _TOWERS.finditer(normalized):
            if _tower_count_is_floor_plan_label(normalized, match.start(), match.end()):
                continue
            value = local_number(match["n"], integer=True)
            if value is not None and 1 <= value <= 300:
                before = normalized[max(0, match.start() - 70) : match.start()]
                target_before = normalized[max(0, match.start() - 220) : match.start()]
                after = normalized[match.end() : match.end() + 110]
                non_apartment_tower = bool(
                    re.match(
                        r"\s*(?:can ho\s+(?:khach san|du lich|luu tru)|"
                        r"(?:phong\s+)?khach san|hotel|van phong|office|thuong mai)\b",
                        after,
                    )
                )
                non_tower_block = "block" in match.group() and bool(
                    re.match(r"\s*(?:nha pho|nha lien ke)\b", after)
                )
                approximate = bool(
                    re.search(r"\b(?:khoang|gan|hon|tren|duoi|xap xi)\s*$", before)
                )
                tower_subtotal = _tower_count_is_subtotal(normalized, match, value)
                phase_component_scope = source == "description" and (
                    _tower_phase_count_claim_scope(
                        normalized[: match.start()], project_name
                    )
                    or _tower_parent_component_count_scope(
                        normalized[: match.start()], project_name
                    )
                )
                project_total = bool(
                    re.search(
                        r"(?:\b(?:quy mo|toan khu|tong cong)\b[^.!?]{0,45}|"
                        r"\b(?:du an|cong trinh)\b[^.!?]{0,35}"
                        r"\b(?:gom|bao gom|co)\b[^.!?]{0,20}|"
                        r"\b(?:gom|bao gom)\b[^.!?]{0,20})$",
                        before,
                    )
                )
                if source == "description":
                    target_context = (
                        _target_project_name_anchors_clause(target_before, project_name)
                        if _project_name_tokens(project_name)
                        else _target_project_context(target_before, project_name)
                    )
                    project_total = (
                        project_total
                        and target_context
                        and not _enumerated_component(before, after, field)
                        and not tower_subtotal
                        and not non_tower_block
                    )
                elif (
                    _enumerated_component(before, after, field)
                    or tower_subtotal
                    or non_tower_block
                ):
                    project_total = False
                claims.append(
                    _claim(
                        value,
                        raw=snippet(match),
                        source=source,
                        rule_id="tower_count_v1",
                        scope=(
                            "approximate"
                            if approximate
                            else "non_apartment_towers"
                            if non_apartment_tower
                            else "non_tower_blocks"
                            if non_tower_block
                            else "component_or_phase"
                            if phase_component_scope
                            else "project_total_explicit"
                            if project_total
                            else "project_unknown"
                        ),
                    )
                )
    elif field == "total_units":
        unit_sentence_boundary = re.compile(r"[!?;\n]|(?<!\d)\.(?!\d)")
        for match in _UNITS.finditer(normalized):
            value = local_number(match["n"], integer=True)
            if value is not None and 1 <= value <= 1_000_000:
                before = normalized[max(0, match.start() - 70) : match.start()]
                target_before = normalized[max(0, match.start() - 220) : match.start()]
                approximate = bool(
                    re.search(r"\b(?:khoang|gan|hon|tren|duoi|xap xi)\s*$", before)
                )
                after = normalized[match.end() : match.end() + 110]
                generic_unit_count = match.group().endswith("can")
                low_rise = generic_unit_count and bool(
                    re.match(
                        r"\s*(?:nha(?:\s+lien ke)?\b|biet thu\b|lien ke\b|"
                        r"shophouse\b|villa\b)",
                        after,
                    )
                )
                low_rise = low_rise or (
                    generic_unit_count
                    and bool(
                        re.search(
                            r"\b(?:nha pho|biet thu|nha lien ke|shophouse)\s+"
                            r"(?:gom|co|tong so|bao gom)?\s*$",
                            before[-65:],
                        )
                    )
                )
                if match.group().endswith("can ho") and re.match(
                    r"\s+lien ke\b", after
                ):
                    low_rise = True
                non_apartment_product = bool(
                    match.group().endswith("can ho")
                    and re.match(
                        r"\s+(?:thuong mai|dich vu|shophouse|officetel|condotel|"
                        r"khach san)\b",
                        after,
                    )
                )
                project_total = bool(
                    re.search(
                        r"(?:\b(?:tong so|tong cong|toan khu|co quy mo)\b[^.!?]{0,45}|"
                        r"\b(?:cung cap|cung ung)\b[^.!?]{0,45}|"
                        r"\b(?:du an|cong trinh)\b[^.!?]{0,35}"
                        r"\b(?:gom|bao gom|cung cap|co)\b[^.!?]{0,20}|"
                        r"\b(?:gom|bao gom|cung cap)\b[^.!?]{0,20})$",
                        before,
                    )
                )
                per_component_before = normalized[
                    max(0, match.start() - 180) : match.start()
                ]
                per_component = _per_component_units(
                    per_component_before, after, project_name
                )
                subtotal = _unit_count_is_subtotal(
                    normalized, match, value, project_name
                )
                mixed_type = _mixed_unit_type_context(before, match.group(), after)
                mixed_type = mixed_type or _count_has_mixed_unit_breakdown(after)
                if match.group().endswith("can"):
                    prior_context = normalized[
                        max(0, match.start() - 220) : match.start()
                    ]
                    explicit_apartment_cue = _explicit_apartment_count_label(
                        normalized[max(0, match.start() - 90) : match.start()]
                    )
                    mixed_breakdown = _count_has_mixed_unit_breakdown(after)
                    mixed_type = mixed_type or bool(
                        re.search(r"\bquy mo\s*[:\-]?\s*$", prior_context)
                        and re.search(r"\bcan ho\b", prior_context)
                        and re.search(
                            r"\b(?:shophouse|officetel|condotel|nha lien ke|"
                            r"biet thu|villa|nha pho)\b",
                            prior_context,
                        )
                        and not (explicit_apartment_cue and not mixed_breakdown)
                    )
                    sentence_start = max(
                        (
                            boundary.end()
                            for boundary in unit_sentence_boundary.finditer(
                                normalized, 0, match.start()
                            )
                        ),
                        default=0,
                    )
                    next_boundary = re.search(
                        unit_sentence_boundary, normalized[match.end() :]
                    )
                    sentence_end = (
                        match.end() + next_boundary.start()
                        if next_boundary
                        else len(normalized)
                    )
                    sentence = normalized[sentence_start:sentence_end]
                    mixed_type = mixed_type or bool(
                        re.search(r"\bcan ho\b", sentence)
                        and re.search(
                            r"\b(?:shophouse|officetel|condotel|nha lien ke|"
                            r"biet thu|villa|nha pho)\b",
                            sentence,
                        )
                        and not (explicit_apartment_cue and not mixed_breakdown)
                    )
                per_component = per_component or bool(
                    re.search(
                        r"\b(?:cua|tai)\s+(?:toa|block|don nguyen)\b",
                        before[-55:],
                    )
                )
                enumerated = _enumerated_component(before, after, field)
                explicit_whole_project_total = bool(
                    source == "description"
                    and re.search(
                        r"\b(?:toan bo du an|toan du an|toan khu|toan bo khu)\b"
                        r"[^.!?;\n]{0,120}\b(?:tong so|tong cong|co quy mo)\b",
                        before,
                    )
                    and _target_project_context(target_before, project_name)
                )
                if explicit_whole_project_total:
                    project_total = True
                    per_component = False
                    enumerated = False
                    subtotal = False
                if source == "description":
                    project_total = (
                        project_total
                        and _target_project_context(target_before, project_name)
                        and not per_component
                        and not enumerated
                        and not subtotal
                    )
                elif per_component or enumerated or subtotal:
                    project_total = False
                claims.append(
                    _claim(
                        value,
                        raw=snippet(match),
                        source=source,
                        rule_id="unit_count_v1",
                        scope=(
                            "non_apartment_units"
                            if low_rise or non_apartment_product
                            else "mixed_unit_types"
                            if mixed_type
                            else "component_or_phase"
                            if source == "description"
                            and _phase_limited_count_conflict(
                                field,
                                value,
                                text,
                                candidate_span=(match.start(), match.end()),
                            )
                            else "per_component"
                            if per_component or enumerated or subtotal
                            else "approximate"
                            if approximate
                            else "project_total_explicit"
                            if project_total
                            else "project_unknown"
                        ),
                    )
                )
    elif field == "num_floors":
        ranges = list(_FLOOR_RANGE.finditer(normalized))
        for match in _FLOORS.finditer(normalized):
            n = int(match["n"])
            after = normalized[match.end() : match.end() + 30]
            if re.match(r"\s*(?:ham|tum)\b", after):
                continue
            if any(
                range_match.start() <= match.start() < range_match.end()
                for range_match in ranges
            ):
                continue
            if 1 <= n <= 150:
                component = bool(
                    re.match(
                        r"\s*(?:can ho|thuong mai|dich vu|van phong|ky thuat)\b",
                        after,
                    )
                )
                claims.append(
                    _claim(
                        n,
                        raw=snippet(match),
                        source=source,
                        rule_id="above_ground_floors_v1",
                        scope="component_floor" if component else "project_unknown",
                    )
                )
        for match in ranges:
            claims.append(
                _claim(
                    f"{match['lo']}-{match['hi']}",
                    raw=snippet(match),
                    source=source,
                    rule_id="floor_range_v1",
                    scope="tower_range",
                )
            )
    elif field == "land_area":
        for match in _AREA.finditer(normalized):
            before = normalized[max(0, match.start() - 260) : match.start()]
            target_before = normalized[max(0, match.start() - 450) : match.start()]
            after = normalized[match.end() : match.end() + 400]
            has_site_area_breakdown = bool(
                re.search(r"\b(?:tong dien tich|dien tich quy hoach)\b", before)
                and re.search(
                    r"\btrong do\b.{0,320}\b(?:dien tich (?:khu )?dat|"
                    r"dat cong trinh|quy dat|khu dat)\b",
                    after,
                )
            )
            land_context = (
                _explicit_land_context(before, after)
                or has_site_area_breakdown
                or bool(
                    re.search(r"\b(?:quy mo du an|dien tich du an)\b", before[-140:])
                )
            )
            if not structured and not land_context:
                continue
            if _land_component_context(before, after):
                continue
            sentence_boundary = re.compile(r"[!?;\n]|(?<!\d)\.(?!\d)")
            sentence_before = sentence_boundary.split(target_before)[-1]
            sentence_after = sentence_boundary.split(after, maxsplit=1)[0]
            local_scope = sentence_before[-100:] + " " + sentence_after[:100]
            partial_project_area = source == "description" and bool(
                re.search(
                    r"\b(?:la\s+)?mot phan\b.{0,45}\b(?:thuoc|khu dat|quy dat)\b",
                    local_scope,
                )
            )
            parent_project_area = source == "description" and (
                _parent_project_land_area_context(target_before, project_name)
            )
            phase_area = source == "description" and bool(
                re.search(
                    r"\b(?:dien tich|quy mo)\b.{0,45}\bgiai doan\s*\d*\b",
                    local_scope,
                )
                or re.search(
                    r"\bgiai doan\s*\d*\b.{0,45}\b(?:dien tich|quy mo)\b",
                    local_scope,
                )
            )
            phase_or_partial_scope = (
                partial_project_area or phase_area or parent_project_area
            )
            target_context = source != "description" or _target_project_context(
                target_before, project_name
            )
            target_context = target_context and not phase_or_partial_scope
            if source == "description" and re.search(
                r"\b1\s+trong\s+\d+\s+toa\s+thap\s+doi\b", target_before
            ):
                target_context = False
            if source == "description" and _PARENT_AREA_CONTEXT.search(after):
                parent_match = _PARENT_AREA_CONTEXT.search(after)
                parent_tokens = _project_name_tokens(project_name)
                if parent_match and not all(
                    re.search(rf"\b{re.escape(token)}\b", after[parent_match.end() :])
                    for token in parent_tokens
                ):
                    continue
            value = local_number(match["n"])
            if value is None:
                continue
            square_metres = float(value) * (10_000 if match["unit"] == "ha" else 1)
            if square_metres <= 0:
                continue
            area_range = _area_range_context(normalized, match)
            implausible_magnitude = square_metres > 10_000_000
            claims.append(
                _claim(
                    int(square_metres) if square_metres.is_integer() else square_metres,
                    raw=snippet(match),
                    source=source,
                    rule_id="land_area_m2_v1",
                    scope=(
                        "approximate"
                        if _approximate_area(before)
                        else "area_range"
                        if area_range
                        else "implausible_magnitude"
                        if implausible_magnitude
                        else "component_or_phase"
                        if phase_or_partial_scope
                        else "project_total_explicit"
                        if target_context
                        and (land_context or source == "scale.land_area_raw")
                        else "project_unknown"
                    ),
                )
            )
    return claims


def _year_claims(
    field: str, description: str, *, status_context: bool = False
) -> list[dict[str, Any]]:
    normalized, offsets = _fold_with_offsets(description)
    claims: list[dict[str, Any]] = []
    trigger = _YEAR_TRIGGERS[field]
    for match in trigger.finditer(normalized):
        tail = normalized[match.end() : match.end() + 75]
        year = _YEAR.search(tail)
        if not year:
            continue
        between = tail[: year.start()]
        # A new sentence or heading before the year means it may be unrelated.
        if re.search(r"[!?]|\.(?!\d)", between):
            continue
        before = normalized[max(0, match.start() - 80) : match.start()]
        clause_before = re.split(r"[.!?]", before)[-1]
        nearby = clause_before + normalized[match.start() : match.end() + year.end()]
        if status_context:
            after_year = match.end() + year.end()
            nearby += normalized[after_year : after_year + 55]
        planned = any(term in nearby for term in _PLANNED) or "de kip" in nearby
        actual = "da " in clause_before[-35:] or any(
            term in nearby for term in ("vao nam", "ngay", "tu nam", "trong nam")
        )
        if field == "construction_start_year" and "khoi cong vao" in nearby:
            actual = True
        temporal_status = "planned" if planned else "actual" if actual else "unknown"
        scope = (
            "component_or_phase"
            if any(
                term in nearby
                for term in (
                    _PARTIAL_COMPLETION if field == "completion_year" else _PHASE
                )
            )
            or _COMPONENT_BLOCK.search(nearby)
            or _NUMBERED_ZONE.search(nearby)
            else "project_unknown"
        )
        if status_context and any(
            term in nearby for term in ("so hong", "giay chung nhan")
        ):
            scope = "legal_document"
        if status_context and field == "handover_year":
            other_event = (
                "hoan thanh",
                "dua vao van hanh",
                "mo ban",
                "dang ban",
            )
            if any(term in between for term in other_event):
                scope = "other_status_event"
            after_year_text = normalized[after_year : after_year + 55]
            if after_year_text.lstrip().startswith(":") and any(
                term in after_year_text for term in ("mo ban", "dang ban")
            ):
                scope = "sales_update"
        event_after = normalized[match.end() : match.end() + 35]
        if (
            field == "construction_start_year" and _EXTERNAL_WORK.search(event_after)
        ) or (
            field == "completion_year" and _EXTERNAL_WORK.search(clause_before[-55:])
        ):
            scope = "external_infrastructure"
        if field == "completion_year" and "dang " in clause_before[-12:]:
            temporal_status = "unknown"
        raw_start = max(0, match.start() - 55)
        raw_end = min(len(offsets), match.end() + year.end() + 55)
        claims.append(
            _claim(
                int(year.group()),
                raw=description[offsets[raw_start] : offsets[raw_end - 1] + 1],
                source="selector:.js__prj-detail-content",
                rule_id=f"{field}_phrase_v1",
                scope=scope,
                temporal_status=temporal_status,
            )
        )
    return claims


def extract_project_fields(
    *,
    location: str | None,
    scale: dict[str, str] | None,
    description: str | None,
    project_name: str | None = None,
    status: str | None = None,
) -> tuple[
    dict[str, int | float | str | None],
    dict[str, list[dict[str, Any]]],
    dict[str, str],
    dict[str, list[str]],
]:
    """Return safe values, all claims, extraction states and review reasons."""

    scale = scale or {}
    normalized_description = fold(description) if description else None
    claims: dict[str, list[dict[str, Any]]] = defaultdict(list)
    values: dict[str, int | float | str | None] = dict.fromkeys(FIELDS)
    states: dict[str, str] = {}
    reasons: dict[str, list[str]] = {}

    if location:
        values["address"] = location
        claims["address"].append(
            _claim(
                location,
                raw=location,
                source="alias:location",
                rule_id="location_alias_v1",
            )
        )

    structured = {
        "num_towers": "number_of_towers",
        "num_floors": "number_of_floors",
        "total_units": "number_of_units",
        "land_area": "land_area_raw",
    }
    for field, key in structured.items():
        raw = scale.get(key)
        if raw:
            claims[field].extend(
                _numeric_claims(
                    field,
                    raw,
                    f"scale.{key}",
                    structured=True,
                    project_name=project_name,
                )
            )
            if field == "land_area" and re.search(
                rf"{_NUMBER}\s*[-–]\s*{_NUMBER}\s*(?:m2|ha)", fold(raw)
            ):
                claims[field].append(
                    _claim(
                        "area_range",
                        raw=raw,
                        source=f"scale.{key}",
                        rule_id="land_area_range_review_v1",
                    )
                )
        scale_raw = scale.get("raw")
        if scale_raw:
            claims[field].extend(
                _numeric_claims(
                    field,
                    scale_raw,
                    "scale.raw",
                    structured=False,
                    project_name=project_name,
                )
            )
        # Description supplies candidates, but is not promoted automatically.
        if description and field != "num_floors":
            claims[field].extend(
                _numeric_claims(
                    field,
                    description,
                    "description",
                    structured=False,
                    project_name=project_name,
                )
            )

    if _mixed_scale_unit_scope(scale):
        claims["total_units"].append(
            _claim(
                "mixed_unit_types",
                raw=scale.get("raw", ""),
                source="scale.raw",
                rule_id="mixed_scale_unit_scope_review_v1",
                scope="mixed_unit_types",
            )
        )

    if description:
        for field in _YEAR_TRIGGERS:
            claims[field].extend(_year_claims(field, description))
    if status and "ban giao" in fold(status):
        for claim in _year_claims("handover_year", status, status_context=True):
            claim["source"] = "status"
            if "da ban giao" in fold(status):
                claim["temporal_status"] = "actual"
            claims["handover_year"].append(claim)

    for field in FIELDS:
        if field == "address":
            states[field] = "parsed" if location else "no_candidate_in_parsed_sections"
            continue
        field_claims = claims[field]
        if not field_claims:
            states[field] = "no_candidate_in_parsed_sections"
            continue
        if field in {"num_towers", "total_units"} and (
            _description_aliases_foreign_project(description, project_name)
        ):
            states[field] = "present_ambiguous"
            reasons[field] = ["project_description_identity_mismatch"]
            continue
        if field == "num_towers":
            if _tower_count_phase_scope_conflict(
                description, project_name, field_claims
            ):
                states[field] = "present_ambiguous"
                reasons[field] = ["tower_count_may_belong_to_phase_or_child_project"]
                continue
            assigned_count, assignment_ambiguous, assignment_raw = (
                _apartment_tower_assignment(
                    field_claims, scale, description, project_name
                )
            )
            if assigned_count is not None:
                values[field] = assigned_count
                claims[field].append(
                    _claim(
                        assigned_count,
                        raw=(
                            assignment_raw
                            or "named apartment/non-apartment tower roles"
                        ),
                        source="description",
                        rule_id="apartment_tower_role_assignment_v1",
                        scope="project_total_explicit",
                    )
                )
                states[field] = "parsed"
                continue
            if assignment_ambiguous:
                states[field] = "present_ambiguous"
                reasons[field] = ["ambiguous_non_apartment_tower_role_assignment"]
                continue
            if _tower_count_has_lodging_scope(description, project_name):
                states[field] = "present_ambiguous"
                reasons[field] = ["tower_count_lodging_scope_requires_review"]
                continue
            type_breakdown = _tower_product_type_count_breakdown(
                field_claims, description, project_name
            )
            if type_breakdown:
                apartment_count, total_count, evidence = type_breakdown
                values[field] = apartment_count
                claims[field].append(
                    _claim(
                        apartment_count,
                        raw=evidence,
                        source="description",
                        rule_id="apartment_tower_type_breakdown_v1",
                        scope="project_total_explicit",
                    )
                )
                states[field] = "parsed"
                continue
            anonymous_roles = _anonymous_tower_roles(description, project_name)
            if anonymous_roles:
                apartment_count, total_role_count = anonymous_roles
                structured_counts = {
                    int(claim["value"])
                    for claim in field_claims
                    if isinstance(claim.get("value"), int | float)
                    and str(claim.get("source", "")).startswith("scale.")
                    and claim.get("scope")
                    not in {"approximate", "non_apartment_towers"}
                }
                if structured_counts == {total_role_count}:
                    values[field] = apartment_count
                    evidence = next(
                        (
                            claim["raw"]
                            for claim in field_claims
                            if claim.get("source") == "description"
                            and claim.get("value") == total_role_count
                        ),
                        "",
                    )
                    claims[field].append(
                        _claim(
                            apartment_count,
                            raw=evidence,
                            source="description",
                            rule_id="apartment_tower_role_inventory_v1",
                            scope="project_total_explicit",
                        )
                    )
                    states[field] = "parsed"
                    continue
                states[field] = "present_ambiguous"
                reasons[field] = ["incomplete_anonymous_tower_role_inventory"]
                continue
            if _commercial_project_title_without_apartments(project_name):
                explicit_apartment_counts = _target_explicit_apartment_tower_counts(
                    description, project_name
                )
                scale_values = {
                    claim["value"]
                    for claim in field_claims
                    if str(claim.get("source", "")).startswith("scale.")
                }
                if not explicit_apartment_counts.intersection(scale_values):
                    states[field] = "present_ambiguous"
                    reasons[field] = ["target_project_title_is_non_residential"]
                    continue
            if _target_project_is_office_only(description, project_name) and not (
                _target_explicit_apartment_tower_counts(description, project_name)
            ):
                states[field] = "present_ambiguous"
                reasons[field] = ["target_project_description_is_office_only"]
                continue
            scale_values = {
                claim["value"]
                for claim in field_claims
                if claim.get("source") in {"scale.number_of_towers", "scale.raw"}
            }
            non_apartment_tower_values = {
                claim["value"]
                for claim in field_claims
                if claim.get("source") == "description"
                and claim.get("scope") == "non_apartment_towers"
            }
            if scale_values & non_apartment_tower_values:
                states[field] = "present_ambiguous"
                reasons[field] = ["tower_count_includes_non_apartment_towers"]
                continue
        if field == "num_towers" and (
            _conflicting_project_block_tower_counts(description, project_name)
            or _conflicting_structured_count_claim(
                field, field_claims, description, project_name
            )
        ):
            states[field] = "present_ambiguous"
            reasons[field] = ["conflicting_block_and_tower_counts"]
            continue
        if field == "num_towers" and (
            _tower_count_has_unassigned_mixed_use_scope(
                field_claims, description, project_name
            )
            and not _target_explicit_apartment_tower_counts(description, project_name)
        ):
            states[field] = "present_ambiguous"
            reasons[field] = [
                "mixed_residential_nonresidential_tower_scope_requires_review"
            ]
            continue
        preferred = [c for c in field_claims if str(c["source"]).startswith("scale.")]
        if field == "land_area":
            preferred = [
                c
                for c in preferred
                if c["scope"]
                not in {
                    "approximate",
                    "area_range",
                    "implausible_magnitude",
                    "component_or_phase",
                }
            ]
        preferred.extend(
            c
            for c in field_claims
            if c["source"] == "description" and c["scope"] == "project_total_explicit"
        )
        if field == "num_towers":
            preferred = [
                c
                for c in preferred
                if c["scope"] in {"project_unknown", "project_total_explicit"}
            ]
        elif field == "num_floors":
            preferred = [
                c for c in preferred if c["scope"] in {"project_unknown", "tower_range"}
            ]
        elif field == "total_units":
            apartment_count_label = _scale_units_label_is_apartment_only(scale)
            preferred = [
                c
                for c in preferred
                if c["scope"] in {"project_unknown", "project_total_explicit"}
            ]
            if any(
                c["scope"] == "mixed_unit_types"
                and (
                    not apartment_count_label
                    or c["value"] in {claim["value"] for claim in preferred}
                )
                for c in field_claims
            ):
                states[field] = "present_ambiguous"
                reasons[field] = ["mixed_or_unseparated_unit_types"]
                continue
        if (
            field == "total_units"
            and reasons.get("num_towers") == ["conflicting_block_and_tower_counts"]
            and any(
                str(claim.get("source", "")).startswith("scale.number_of_units")
                or claim.get("source") == "scale.raw"
                for claim in preferred
            )
            and not any(
                claim.get("source") == "description"
                and claim.get("scope") == "project_total_explicit"
                for claim in field_claims
            )
            and not _description_unit_components_sum_to_total(
                field_claims,
                next(
                    claim["value"]
                    for claim in preferred
                    if str(claim.get("source", "")).startswith(
                        ("scale.number_of_units", "scale.raw")
                    )
                ),
            )
        ):
            states[field] = "present_ambiguous"
            reasons[field] = ["unit_total_scope_depends_on_conflicting_tower_counts"]
            continue
        if field in _YEAR_TRIGGERS:
            preferred = [
                c
                for c in field_claims
                if c["temporal_status"] == "actual" and c["scope"] == "project_unknown"
            ]
            if preferred and any(
                c["scope"] == "external_infrastructure" for c in field_claims
            ):
                states[field] = "present_ambiguous"
                reasons[field] = ["external_infrastructure_claim_near_project_claim"]
                continue
        if field == "total_units" and not preferred:
            candidate_values = {
                claim["value"]
                for claim in field_claims
                if isinstance(claim.get("value"), int | float)
                and claim.get("scope")
                not in {"non_apartment_units", "non_apartment_towers"}
            }
            mixed_non_apartment_inventory = any(
                claim.get("scope") == "non_apartment_units" for claim in field_claims
            ) and bool(
                normalized_description
                and re.search(
                    r"\b\d+\s+tang\b.{0,180}\bcan ho\b|\bmoi tang\b.{0,100}\bcan ho\b",
                    normalized_description,
                )
            )
            mixed_commercial_office_inventory = bool(
                normalized_description
                and re.search(r"\bcan ho thuong mai\b", normalized_description)
                and re.search(r"\bvan phong\b", normalized_description)
            )
            if (
                mixed_non_apartment_inventory
                or mixed_commercial_office_inventory
                or any(
                    _apartment_count_pair_mismatch(description, value)
                    or _apartment_component_count_mismatch(description, value)
                    or _component_unit_breakdown_mismatch(description, value)
                    or _unit_inventory_breakdown_mismatch(description, value)
                    or _target_project_unit_count_conflict(
                        description, value, project_name
                    )
                    or _mixed_unit_total_in_description(
                        description,
                        value,
                        normalized=normalized_description,
                        apartment_count_label=apartment_count_label,
                    )
                    for value in candidate_values
                )
            ):
                states[field] = "present_ambiguous"
                reasons[field] = ["conflicting_or_mixed_project_unit_total"]
                continue
        if not preferred:
            if field == "land_area" and any(
                c["scope"]
                in {
                    "area_range",
                    "implausible_magnitude",
                    "component_or_phase",
                }
                for c in field_claims
            ):
                states[field] = "present_ambiguous"
                reasons[field] = ["land_area_range_phase_or_partial_project_scope"]
            else:
                states[field] = "present_text_candidate"
            continue
        distinct = {c["value"] for c in preferred}
        repeated_raw_counts = (
            field in {"num_towers", "total_units"}
            and sum(c["source"] == "scale.raw" for c in preferred) > 1
        )
        # A structured value that disagrees with raw scale is a source conflict.
        structured_values = {
            c["value"]
            for c in preferred
            if str(c["source"]).startswith("scale.number_")
            or c["source"] == "scale.land_area_raw"
        }
        raw_values = {c["value"] for c in preferred if c["source"] == "scale.raw"}
        if field == "num_floors" and any(isinstance(value, str) for value in distinct):
            distinct = set()
        if (
            repeated_raw_counts
            or len(distinct) != 1
            or (structured_values and raw_values and structured_values != raw_values)
        ):
            states[field] = "present_ambiguous"
            reasons[field] = ["conflicting_or_range_claims"]
            continue
        value = next(iter(distinct))
        if field == "total_units" and _unit_count_exceeds_floor_capacity(
            value, description, values.get("num_towers")
        ):
            states[field] = "present_ambiguous"
            reasons[field] = ["unit_total_exceeds_floor_capacity"]
            continue
        if field == "total_units" and _unit_total_conflicts_with_floor_schedule(
            value, description, values.get("num_towers"), project_name
        ):
            states[field] = "present_ambiguous"
            reasons[field] = ["unit_total_conflicts_with_floor_density_schedule"]
            continue
        if field == "total_units" and _unit_total_conflicts_with_floor_schedule(
            value, description, values.get("num_towers"), project_name
        ):
            states[field] = "present_ambiguous"
            reasons[field] = ["unit_total_conflicts_with_floor_density_schedule"]
            continue
        if field == "total_units" and _phase_limited_count_conflict(
            field, value, description
        ):
            states[field] = "present_ambiguous"
            reasons[field] = ["count_may_belong_to_project_phase"]
            continue
        if field in {"num_towers", "total_units"} and _matching_approximate_count_claim(
            field, value, field_claims, description, project_name
        ):
            states[field] = "present_ambiguous"
            reasons[field] = ["project_count_is_stated_as_approximate"]
            continue
        if field == "total_units" and (
            _conflicting_structured_count_claim(
                field, field_claims, description, project_name
            )
            or _unit_inventory_breakdown_mismatch(description, value)
            or _target_project_unit_count_conflict(description, value, project_name)
            or _apartment_count_pair_mismatch(description, value)
            or _apartment_component_count_mismatch(description, value)
            or _mixed_unit_total_in_description(
                description,
                value,
                normalized=normalized_description,
                apartment_count_label=apartment_count_label,
            )
            or _component_unit_breakdown_mismatch(description, value)
        ):
            states[field] = "present_ambiguous"
            reasons[field] = ["conflicting_or_mixed_project_unit_total"]
            continue
        if field == "land_area":
            conflicting_land_claims = [
                claim
                for claim in field_claims
                if claim["source"] == "description"
                and claim["scope"] == "project_unknown"
                and claim["value"] != value
                and _land_claim_has_local_plot_label(claim)
            ]
            if (
                conflicting_land_claims
                or _conflicting_project_land_claims(
                    field_claims, value, description, project_name
                )
                or _land_breakdown_mismatch(description, value, project_name)
                or _land_area_phase_precision_conflict(field_claims, value)
                or _project_address_identity_conflict(description, project_name)
                or _conflicting_project_land_area_claim(
                    description,
                    value,
                    project_name,
                    normalized=normalized_description,
                )
            ):
                states[field] = "present_ambiguous"
                reasons[field] = ["conflicting_or_inconsistent_land_area_claims"]
                continue
        values[field] = value
        states[field] = "parsed"
    return values, dict(claims), states, reasons
