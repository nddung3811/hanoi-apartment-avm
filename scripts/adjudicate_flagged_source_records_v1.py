"""Gate-bound source adjudication for flagged nonheldout records only."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

ROOT=Path(__file__).resolve().parents[1]
PARSER_PATH=ROOT/"src/avm/parsing/batdongsan.py"
sys.path.insert(0,str(ROOT/"src"))
from avm.parsing.batdongsan import BatdongsanDetailParser,_label_values,_lookup,_short_info
from avm.parsing.normalization import normalize_area

GATE_SCHEMA="avm.full-population-qa.access-gate.v1"
QUEUE_SCHEMA="avm.full-population-qa.flagged-source-queue.v1"
VERDICTS={"SOURCE_SUPPORTED","CONFIRMED_TARGET_ERROR","CONFIRMED_AREA_ERROR","CONFIRMED_PAIRING_ERROR","OUT_OF_SCOPE","UNRESOLVED","STRUCTURAL_WARNING_ONLY"}
TARGET_KEYS={"record_index","observation_id","source_listing_id","property_cluster_id","current_asking_price_vnd","previous_asking_price_vnd","proposed_asking_price_vnd","source_asking_price_vnd","source_price_vnd","source_price_per_sqm_vnd","source_area_text","unit_tuple_price_vnd","unit_tuple_area_m2","area_m2","candidate_area_m2","unit_tuple_source_row","unit_tuple_extraction_method","unit_tuple_evidence","source_snapshot_path","source_snapshot_sha256","source_parser_version","current_version_id","current_source_path","current_target_status","legacy_price_flags","price_quality","target_quality","price_outlier_reason","price_scope","area_scope","binding","sale_or_rent","property_use","unit_count","title_summary_body_match","metadata_city","coordinate_city","metadata_project_id","coordinate_project_id","metadata_tower_id","metadata_building_id","project_identity_status","tower_identity_status","building_identity_status","source_json_path","source_evidence_sha256","source_byte_start","source_byte_end","evidence_fields","evidence_truncated_char_count","evidence_oversized_fields"}

def sha(p:Path)->str:
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def read_json(p:Path)->Any:
    return json.loads(p.read_text(encoding="utf-8"),parse_constant=lambda x:(_ for _ in ()).throw(ValueError(x)))

def read_jsonl(p:Path)->list[dict[str,Any]]:
    rows=[]
    with p.open(encoding="utf-8") as f:
        for n,line in enumerate(f,1):
            row=json.loads(line,parse_constant=lambda x:(_ for _ in ()).throw(ValueError(x)))
            if not isinstance(row,dict): raise ValueError(f"record_not_object:{n}")
            rows.append(row)
    return rows

def norm(s:str)->str:
    return re.sub(r"\s+"," ",unicodedata.normalize("NFKC",s)).casefold().strip()

def fold(s:str)->str:
    v=unicodedata.normalize("NFKD",s.casefold())
    return "".join(c for c in v if not unicodedata.combining(c)).replace("đ","d")

def redact(s:str)->str:
    s=re.sub(r"(?<!\d)(?:\+?84|0)(?:[ .-]?\d){8,11}(?!\d)","[PHONE]",s)
    return re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}","[EMAIL]",s)

def explicit_non_apartment_title(title:str)->bool:
    folded=fold(title)
    # Apartment/compound cues veto; a later generic "view" phrase does not
    # cancel a clear leading sale/type phrase (e.g. "Bán biệt thự ... view biển").
    if re.search(r"\b(?:can ho|chung cu|sky villa|duplex|penthouse|biet thu tren khong|villa tren khong)\b",folded):
        return False
    rest=folded.strip(); had_prefix=False; had_transaction=False
    m=re.match(r"^(?:hot|hang\s+ngop|hang\s+hot)\s*[\W_]*\s*",rest)
    if m: rest=rest[m.end():]; had_prefix=True
    m=re.match(r"^(?:ban|mua|chuyen\s+nhuong|can\s+ban)(?:\s+(?:gap|nhanh))?\s+",rest)
    if m: rest=rest[m.end():]; had_transaction=True
    rest=re.sub(r"^\d+\s+", "", rest)
    if rest.startswith("can "):
        if not (had_prefix or had_transaction): return False
        rest=rest[4:]
    return bool(re.match(r"^(?:dat\s+nen|lo\s+dat|o\s+dat|dat|nen|lo\s+goc|biet\s+thu|nha\s+pho\s+lien\s+ke|nha\s+lien\s+ke|villa)\b",rest))

def ambiguous_villa_marketing_title(title:str)->bool:
    folded=fold(title)
    return bool(re.search(r"\b(?:villa|biet thu)\b",folded) and
                re.search(r"\b(?:mezza|tren cao|toa nha)\b",folded) and
                not re.search(r"\b(?:ban|mua|chuyen\s+nhuong|can\s+ban)\b",folded))

def unique_raw_span(raw:bytes,value:str|None)->dict[str,Any]|None:
    """Pin literal UTF-8 evidence bytes; transformed/entity-only text is not proof."""
    if not isinstance(value,str) or not value.strip(): return None
    needle=value.strip().encode("utf-8"); start=raw.find(needle)
    if start<0 or raw.find(needle,start+1)>=0: return None
    return {"byte_start":start,"byte_end":start+len(needle),"slice_sha256":hashlib.sha256(needle).hexdigest()}

def primary_container_span(raw:bytes)->tuple[int,int]|None:
    """Locate the literal re__pr-container div; fail closed on malformed/duplicate markup."""
    token=re.compile(rb"</?div\b[^>]*>",re.I); starts=[]; depth=0; selected_depth=None
    for m in token.finditer(raw):
        tag=m.group(0)
        if tag[1:2]==b"/":
            if selected_depth is not None and depth==selected_depth:
                starts.append((container_start,m.end()))
                selected_depth=None
            depth=max(0,depth-1)
            continue
        depth+=1
        if selected_depth is None and re.search(rb"\bclass\s*=\s*(['\"])[^'\"]*\bre__pr-container\b[^'\"]*\1",tag,re.I):
            container_start=m.start(); selected_depth=depth
    return starts[0] if len(starts)==1 else None

def header_field_nodes(primary:Any, field:str)->list[tuple[int,str,str]]:
    """Return (ordinal, selector, displayed value) for labelled header fields."""
    out=[]
    for ordinal,item in enumerate(primary.select(".re__pr-short-info .re__pr-short-info-item")):
        text=_short_info_value(item,field)
        if text is not None:
            value=item.select_one(".re__pr-short-info-item-value, .value")
            out.append((ordinal,".re__pr-short-info .re__pr-short-info-item", " ".join(value.stripped_strings) if value else text))
    return out

def _short_info_value(item:Any,field:str)->str|None:
    title=item.select_one(".re__pr-short-info-item-title, .title")
    label=fold(title.get_text(" ",strip=True)) if title else fold(item.get_text(" ",strip=True))
    labels=("gia","khoang gia","muc gia","gia du kien") if field=="price" else ("dien tich",)
    if not any(label==name or (title is None and label.startswith(name+" ")) for name in labels): return None
    value=item.select_one(".re__pr-short-info-item-value, .value")
    if value is not None: return " ".join(value.stripped_strings)
    return re.sub(r"^(?:khoang gia|muc gia|gia du kien|gia|dien tich)\s*", "", label, flags=re.I)

def raw_div_class_spans(raw:bytes, bounds:tuple[int,int]|None, class_name:str|None, element_id:str|None=None)->list[tuple[int,int,bytes]]:
    """Capture exact raw div ranges selected by class/id inside a known parent."""
    if bounds is None: return []
    start,end=bounds; stack=[]; found=[]
    token=re.compile(rb"</?div\b[^>]*>",re.I)
    for m in token.finditer(raw,start,end):
        tag=m.group(0)
        if tag[1:2]==b"/":
            if stack:
                item=stack.pop()
                if item[1] and start<=item[0]<m.end()<=end: found.append((item[0],m.end(),raw[item[0]:m.end()]))
        else:
            cls=re.search(rb"\bclass\s*=\s*(['\"])(.*?)\1",tag,re.I|re.S)
            ident=re.search(rb"\bid\s*=\s*(['\"])(.*?)\1",tag,re.I|re.S)
            has_class=bool(class_name and cls and re.search(rb"(?:^|\s)"+re.escape(class_name.encode())+rb"(?:\s|$)",cls.group(2),re.I))
            has_id=bool(element_id and ident and ident.group(2).decode("ascii","ignore")==element_id)
            stack.append((m.start(),has_class or has_id))
    return sorted(found)

def raw_header_item_spans(raw:bytes, primary_span:tuple[int,int]|None)->list[tuple[int,int,bytes]]:
    """Capture raw outerHTML ranges for short-info item divs under primary info."""
    return raw_div_class_spans(raw,primary_span,"re__pr-short-info-item")

def raw_primary_info_spans(raw:bytes, container_span:tuple[int,int]|None)->list[tuple[int,int,bytes]]:
    by_class=raw_div_class_spans(raw,container_span,"re__pr-info")
    by_id=raw_div_class_spans(raw,container_span,None,"product-detail-web")
    unique={(a,b):(a,b,data) for a,b,data in by_class+by_id}
    return sorted(unique.values())

def header_raw_spans(raw:bytes, container_span:tuple[int,int]|None, nodes:list[tuple[int,str,str]], item_spans:list[tuple[int,int,bytes]], expected:str|None)->dict[str,Any]:
    """Bind one labelled header field to a literal within that exact raw DOM node."""
    if container_span is None or not expected: return {"spans":[],"eligible_node_count":0,"literal_count":0}
    eligible=[node for node in nodes if norm(node[2])==norm(expected)]
    if len(eligible)!=1: return {"spans":[],"eligible_node_count":len(eligible),"literal_count":0}
    ordinal,selector,value=eligible[0]
    if ordinal>=len(item_spans): return {"spans":[],"eligible_node_count":1,"literal_count":0}
    start,end,outer=item_spans[ordinal]
    needle=value.encode("utf-8"); offsets=[]; pos=0
    while True:
        at=outer.find(needle,pos)
        if at<0: break
        offsets.append(at); pos=at+1
    spans=[]
    if len(offsets)==1:
        absolute=start+offsets[0]
        spans=[{"byte_start":absolute,"byte_end":absolute+len(needle),"slice_sha256":hashlib.sha256(needle).hexdigest(),"outer_html_sha256":hashlib.sha256(outer).hexdigest(),"node_byte_start":start,"node_byte_end":end,"selector":selector,"selector_ordinal":ordinal}]
    return {"spans":spans,"eligible_node_count":1,"literal_count":len(offsets)}

def numeric(raw:str)->float:
    v=raw.strip()
    if re.search(r"[.,]\d{3}$",v): raise ValueError("ambiguous_decimal_grouping")
    if "," in v and "." in v:
        dec="," if v.rfind(",")>v.rfind(".") else "."; other="." if dec=="," else ","
        v=v.replace(other,"").replace(dec,".")
    elif "," in v or "." in v:
        sep="," if "," in v else "."; a,b=v.split(sep,1)
        v=a+b if len(b)==3 else a+"."+b
    return float(v)

def money_area_counts(text:str)->tuple[list[int],list[float]]:
    """Parse one unique total and one exact area; reject ranges and role ambiguity."""
    num=r"\d+(?:[.,]\d+)?"; m_units=r"trieu|tr"
    txt=fold(text)
    per_area=re.search(r"(?:/\s*m\s*(?:2|²)|m\s*(?:2|²)\s*/|trieu\s*/\s*m|m\s*(?:2|²)\s*moi|moi\s+m\s*(?:2|²))",txt,re.I)
    payment=re.search(r"(?:dat\s+coc|coc|thanh\s+toan|tra\s+truoc|tra\s+gop|vay|lai|moi\s+thang|hang\s+thang|/\s*thang|\d+\s*thang|cho\s+thue|gia\s+thue|\d+\s*%|dot\s+\d+|tien\s+do)",txt,re.I)
    ranged=re.search(r"(?:gia\s+tu|chi\s+tu|khoang\s+gia|tu\s+\d|\d\s*(?:-|–|—|den|toi)\s*\d)",txt,re.I)
    if per_area or payment or ranged: return [],[]
    # Work on accent-folded text. A suffix is accepted only when its whole
    # numeric token is consumed; malformed tails such as 8.5 and 1000 fail.
    pat=re.compile(rf"(?P<base>{num})\s*t(?:y|i)(?:\s*(?P<tail>\d{{1,3}})(?!\d|[.,]\d)(?:\s*(?P<tailunit>{m_units})\b)?)?",re.I)
    amounts=[]; covered=[]
    for m in pat.finditer(txt):
        try: value=round(numeric(m.group("base"))*1_000_000_000)
        except ValueError: return [],[]
        tail=m.group("tail"); after=txt[m.end():]
        if tail and re.match(r"\s*m\s*(?:2|²)\b",after,re.I): tail=None
        if tail and re.match(r"\s*(?:slot|cho|xe|oto|o\s+to|parking)\b",after,re.I): tail=None
        if tail:
            if m.group("tailunit"): value+=int(tail)*1_000_000
            else:
                if re.match(r"\s*(?:can|phong|pn|wc|toilet|nguoi)\b",fold(after),re.I): return [],[]
                n=int(tail)
                if n<=99: value+=n*100_000_000
                elif n<=999: value+=n*1_000_000
                else: return [],[]
        amounts.append(value); covered.append(m.span())
        rest=txt[m.end():]
        continuation=re.match(r"(?:\s*\d|[.,]\d)",rest)
        if continuation: return [],[]
    other=re.compile(rf"(?P<n>{num})\s*(?P<u>{m_units}|dong|d|vnd)\b",re.I)
    for m in other.finditer(txt):
        if any(a<=m.start() and m.end()<=b for a,b in covered): continue
        try: amounts.append(round(numeric(m.group("n"))*(1_000_000 if m.group("u").casefold() in {"trieu","tr"} else 1)))
        except ValueError: return [],[]
    areas=[]
    for m in re.finditer(rf"(?<![\d.,])({num})\s*m\s*(?:2|²)",text,re.I):
        parsed=normalize_area(m.group(0))
        if parsed.semantics.name=="EXACT" and parsed.value_m2 is not None:
            v=float(parsed.value_m2)
            if not any(abs(v-x)<0.01 for x in areas): areas.append(v)
    if len(amounts)!=1: amounts=[]
    whole=normalize_area(text)
    if len(areas)!=1 or whole.semantics.name!="EXACT" or whole.gross_m2 is not None: areas=[]
    return amounts,areas

def validate(gate_path:Path,queue_path:Path,target_path:Path,overlay_path:Path,out:Path):
    gate=read_json(gate_path)
    if gate.get("schema_version")!=GATE_SCHEMA or gate.get("status")!="PASS" or gate.get("phase")!="FLAGGED_SOURCE_ADJUDICATION": raise ValueError("root_source_adjudication_gate_not_pass")
    if gate.get("source_target_decode_authorized") is not True or gate.get("protected_target_decode_authorized") is not False: raise ValueError("gate_target_scope_invalid")
    qdoc=read_json(queue_path)
    if qdoc.get("schema_version")!=QUEUE_SCHEMA or qdoc.get("status")!="PASS": raise ValueError("approved_flagged_source_queue_required")
    for path,key in ((queue_path,"flag_queue_sha256"),(target_path,"target_packet_sha256"),(overlay_path,"current_overlay_sha256")):
        if sha(path)!=gate.get(key): raise ValueError(f"gate_hash_mismatch:{key}")
    if gate.get("producer_code_sha256")!=sha(Path(__file__)) or gate.get("parser_code_sha256")!=sha(PARSER_PATH): raise ValueError("gate_code_hash_mismatch")
    if out.exists(): raise FileExistsError("refusing_to_overwrite_adjudication_output")
    targets=read_jsonl(target_path); tby={}
    for row in targets:
        if set(row)-TARGET_KEYS: raise ValueError("target_packet_has_unapproved_fields")
        i=row.get("record_index")
        if not isinstance(i,int) or isinstance(i,bool) or i in tby: raise ValueError("target_index_missing_or_duplicate")
        tby[i]=row
    overlays=read_jsonl(overlay_path); oby={r.get("observation_id"):r for r in overlays}
    if len(oby)!=len(overlays) or any(r.get("protected") is not False or r.get("source_match") is not True for r in overlays): raise ValueError("overlay_scope_invalid")
    queue=qdoc.get("records"); approved=gate.get("authorized_records")
    if not isinstance(queue,list) or not queue or not isinstance(approved,list) or not approved: raise ValueError("missing_flag_queue_or_allowlist")
    qby={}; aby={}
    for r in queue:
        i=r.get("record_index")
        if not isinstance(i,int) or i in qby or r.get("heldout_masked") is not False: raise ValueError("queue_duplicate_or_mask_invalid")
        qby[i]=r
    for r in approved:
        i=r.get("record_index")
        if not isinstance(i,int) or i in aby or r.get("heldout_masked") is not False: raise ValueError("gate_duplicate_or_mask_invalid")
        aby[i]=r
    if set(qby)!=set(aby) or set(qby)!=set(tby) or len(qby)!=gate.get("authorized_record_count"): raise ValueError("authorized_index_sets_do_not_align")
    paths={}
    for i,q in qby.items():
        a=aby[i]; t=tby[i]
        for k in ("observation_id","source_listing_id","property_cluster_id"):
            if q.get(k)!=a.get(k) or q.get(k)!=t.get(k): raise ValueError(f"identity_join_mismatch:{i}:{k}")
        o=oby.get(q["observation_id"])
        if not o or o.get("protected") is not False: raise ValueError("overlay_observation_or_mask_mismatch")
        if o.get("source_listing_id") not in (None,q.get("source_listing_id")) or o.get("property_cluster_id") not in (None,q.get("property_cluster_id")): raise ValueError("overlay_listing_or_cluster_mismatch")
        if (t.get("source_snapshot_path") is not None and t.get("source_snapshot_path")!=a.get("source_snapshot_path")) or (t.get("source_snapshot_sha256") is not None and t.get("source_snapshot_sha256")!=a.get("source_snapshot_sha256")): raise ValueError("snapshot_packet_gate_mismatch")
        if a.get("source_snapshot_path") is None or a.get("source_snapshot_sha256") is None:
            if a.get("source_snapshot_path") is not None or a.get("source_snapshot_sha256") is not None: raise ValueError("snapshot_path_hash_pair_incomplete")
            paths[i]=None
            continue
        p=(ROOT/str(a["source_snapshot_path"])).resolve()
        if ROOT.resolve() not in p.parents or not p.is_file() or not re.match(rf"^{re.escape(str(q['source_listing_id']))}(?:-|\.html$)",p.name,re.I): raise ValueError("snapshot_path_or_filename_invalid")
        if not re.fullmatch(r"[0-9a-f]{64}",str(a.get("source_snapshot_sha256"))): raise ValueError("snapshot_hash_invalid")
        paths[i]=p
    return gate,qby,tby,oby,aby,paths

def base(q,t,o,path,h,verdict,reason,parsed=None,**extra):
    row={"record_index":q["record_index"],"observation_id":q["observation_id"],"source_listing_id":q["source_listing_id"],"property_cluster_id":q["property_cluster_id"],
      "protected_mask":False,"current_population_group":o.get("current_population_group"),"current_status":o.get("current_status"),
      "verdict":verdict,"reason_code":reason,"source_snapshot_path":path,"source_snapshot_sha256":h,"evidence_status":"HASH_VERIFIED_PRIMARY_CONTAINER_ONLY",
      "parser_version":getattr(parsed,"parser_version",None),"parser_warnings":list(getattr(parsed,"parser_warnings",())),
      "candidate_target_vnd":t.get("current_asking_price_vnd"),"candidate_area_m2":t.get("candidate_area_m2",t.get("area_m2")),
      "source_json_proof":{"path":t.get("source_json_path"),"sha256":t.get("source_evidence_sha256"),"byte_start":t.get("source_byte_start"),"byte_end":t.get("source_byte_end"),
        "current_target_before_vnd":t.get("previous_asking_price_vnd"),"current_target_after_vnd":t.get("current_asking_price_vnd"),
        "proposed_target_vnd":t.get("proposed_asking_price_vnd"),"historical_source_tuple_price_vnd":t.get("unit_tuple_price_vnd"),
        "tuple_superseded_by_applied_current_correction":bool(o.get("applied_correction_history"))}}
    row.update(extra); return row

def adjudicate(q,t,o,raw,path,h):
    listing=q["source_listing_id"]
    parsed=BatdongsanDetailParser().parse(raw,url=f"https://batdongsan.com.vn/listing-pr{listing}.html")
    from bs4 import BeautifulSoup
    soup=BeautifulSoup(raw,"html.parser"); container=soup.select_one(".re__pr-container")
    primary=container.select_one("#product-detail-web, .re__pr-info") if container else None
    if container is None or primary is None: return base(q,t,o,path,h,"UNRESOLVED","primary_listing_container_missing",parsed)
    dom_id=BatdongsanDetailParser._listing_id(container,"")
    if dom_id!=listing: return base(q,t,o,path,h,"UNRESOLVED","primary_DOM_listing_id_missing_or_mismatch",parsed,primary_dom_listing_id=dom_id)
    title_node=primary.select_one("h1.re__pr-title, h1"); title=" ".join(title_node.stripped_strings) if title_node else ""
    primary_text=primary.get_text(" ",strip=True)
    short=_short_info(primary); specs=_label_values(primary.select(".re__pr-specs-content-item"))
    ptxt=short.get("price") or _lookup(specs,"khoang gia","muc gia","gia ban","gia")
    atxt=short.get("area") or _lookup(specs,"dien tich")
    container_span=primary_container_span(raw)
    primary_candidates=raw_primary_info_spans(raw,container_span)
    primary_raw_span=(primary_candidates[0][0],primary_candidates[0][1]) if len(primary_candidates)==1 else None
    price_header_nodes=header_field_nodes(primary,"price")
    area_header_nodes=header_field_nodes(primary,"area")
    # The exact labelled `.value` node is authoritative for a displayed total.
    # A sibling `.ext` may show derived VND/m² and must not be concatenated into
    # or counted as another total price.
    if len(price_header_nodes)==1: ptxt=price_header_nodes[0][2]
    if len(area_header_nodes)==1: atxt=area_header_nodes[0][2]
    raw_item_spans=raw_header_item_spans(raw,primary_raw_span)
    price_span_result=header_raw_spans(raw,primary_raw_span,price_header_nodes,raw_item_spans,ptxt)
    area_span_result=header_raw_spans(raw,primary_raw_span,area_header_nodes,raw_item_spans,atxt)
    price_spans=price_span_result["spans"]
    area_spans=area_span_result["spans"]
    price_span=price_spans[0] if price_spans else None
    area_span=area_spans[0] if area_spans else None
    evidence=t.get("unit_tuple_evidence"); tuple_span=unique_raw_span(raw,evidence if isinstance(evidence,str) else None)
    for span in (price_span,area_span,tuple_span):
        if span is not None and (container_span is None or span["byte_start"]<container_span[0] or span["byte_end"]>container_span[1]):
            if span is price_span: price_span=None
            if span is area_span: area_span=None
            if span is tuple_span: tuple_span=None
    # Price and area are separate labelled values. Joining them can make a
    # decimal area look like a fractional-billion price tail (e.g. 5.92B + 95.1m²).
    pa,_=money_area_counts(ptxt or "")
    _,aa=money_area_counts(atxt or "")
    source_price=pa[0] if len(pa)==1 else None; source_area=aa[0] if len(aa)==1 else None
    exact=bool(isinstance(evidence,str) and evidence and norm(evidence) in norm(primary_text))
    tuple_p,tuple_a=money_area_counts(evidence) if exact else ([],[])
    extracted=":extracted_unit:" in q["observation_id"]
    if extracted:
        if exact and len(tuple_p)==1 and len(tuple_a)==1: source_price,source_area=tuple_p[0],tuple_a[0]
        else: return base(q,t,o,path,h,"UNRESOLVED","extracted_unit_quote_not_uniquely_bound_in_primary_DOM",parsed,primary_dom_listing_id=dom_id,
          proof={"exact_primary_DOM_quote":exact,"unique_quote_prices":len(tuple_p),"unique_quote_areas":len(tuple_a)})
    elif parsed.multi_unit_listing is True and (source_price is None or source_area is None):
        return base(q,t,o,path,h,"UNRESOLVED","multiunit_header_pair_not_unique",parsed,primary_dom_listing_id=dom_id)
    elif parsed.multi_unit_listing is None and (source_price is None or source_area is None):
        return base(q,t,o,path,h,"UNRESOLVED","primary_header_pair_or_listing_scope_ambiguous",parsed,primary_dom_listing_id=dom_id)
    crumbs=" ".join(n.get_text(" ",strip=True) for n in container.select(".re__breadcrumb, .re__breadcrumb a, nav.breadcrumb, nav.breadcrumb a"))
    if ambiguous_villa_marketing_title(title):
        return base(q,t,o,path,h,"UNRESOLVED","title_property_use_ambiguous_villa_marketing",parsed,primary_dom_listing_id=dom_id)
    if explicit_non_apartment_title(title):
        return base(q,t,o,path,h,"OUT_OF_SCOPE","primary_title_explicit_non_apartment",parsed,primary_dom_listing_id=dom_id)
    current=t.get("current_asking_price_vnd"); area=t.get("candidate_area_m2",t.get("area_m2"))
    if current is None: return base(q,t,o,path,h,"UNRESOLVED","authorized_current_target_missing",parsed,primary_dom_listing_id=dom_id)
    spans_valid=(tuple_span is not None) if extracted else (bool(price_spans) and bool(area_spans))
    if source_price is None or source_area is None or not spans_valid: return base(q,t,o,path,h,"UNRESOLVED","source_pair_or_literal_raw_span_not_unique",parsed,primary_dom_listing_id=dom_id,
        proof={"price_parse":"unique" if source_price is not None else "ambiguous_or_missing","area_parse":"unique" if source_area is not None else "ambiguous_or_missing","price_raw_span_status":"unique" if price_span else "missing_or_nonunique","area_raw_span_status":"unique" if area_span else "missing_or_nonunique","tuple_raw_span_status":"unique" if tuple_span else "missing_or_nonunique","primary_price_text":redact(ptxt or ""),"primary_area_text":redact(atxt or "")})
    if not isinstance(area,(int,float)): return base(q,t,o,path,h,"UNRESOLVED","authorized_current_area_missing",parsed,primary_dom_listing_id=dom_id)
    ambiguous=(t.get("title_summary_body_match")=="conflict" or t.get("binding") in {"different_unit","unbound","conflicting","unknown"}
      or t.get("price_scope") in {"multiple","range","installment","per_area","rent","commercial","multiunit","ambiguous"}
      or t.get("area_scope") in {"range","combined_multiple_units","per_area_denominator","land_or_nonresidential","ambiguous"})
    if ambiguous and not (extracted and exact and len(tuple_p)==1 and len(tuple_a)==1):
        verdict="UNRESOLVED"; why="source_target_binding_or_scope_ambiguous"
    else:
        peq=abs(float(current)-source_price)<=max(10000,abs(source_price)*0.001); aeq=abs(float(area)-source_area)<=0.05
        if peq and aeq: verdict="SOURCE_SUPPORTED"; why="unique_source_pair_matches_current_label_and_area"
        elif not peq and aeq: verdict="CONFIRMED_TARGET_ERROR"; why="unique_source_total_price_conflicts_area_matches"
        elif peq and not aeq: verdict="CONFIRMED_AREA_ERROR"; why="unique_source_area_conflicts_price_matches"
        else: verdict="CONFIRMED_PAIRING_ERROR"; why="unique_source_pair_conflicts_current_pair"
    quote=redact(evidence) if exact and isinstance(evidence,str) else None
    qb=evidence.encode("utf-8") if quote and isinstance(evidence,str) else None
    bs=raw.find(qb) if qb else -1; be=bs+len(qb) if bs>=0 and raw.find(qb,bs+1)<0 else None
    return base(q,t,o,path,h,verdict,why,parsed,primary_dom_listing_id=dom_id,
      proof={"source_bound_price_vnd":source_price,"source_bound_area_m2":source_area,"candidate_current_price_vnd":current,"candidate_current_area_m2":area,
        "historical_unit_tuple_price_vnd":t.get("unit_tuple_price_vnd"),"price_text_from_primary_DOM":redact(ptxt or ""),"area_text_from_primary_DOM":redact(atxt or ""),
        "primary_price_raw_span":price_span,"primary_area_raw_span":area_span,
        "primary_price_header_raw_spans":price_spans,"primary_area_header_raw_spans":area_spans,
        "primary_price_header_node_count":price_span_result["eligible_node_count"],"primary_price_header_literal_count":price_span_result["literal_count"],
        "primary_area_header_node_count":area_span_result["eligible_node_count"],"primary_area_header_literal_count":area_span_result["literal_count"],
        "primary_raw_span":{"byte_start":primary_raw_span[0],"byte_end":primary_raw_span[1]} if primary_raw_span else None,
        "unit_tuple_raw_span":tuple_span,"primary_container_raw_span":{"byte_start":container_span[0],"byte_end":container_span[1]} if container_span else None,
        "header_multiunit_warning":parsed.multi_unit_listing is True,"exact_tuple_evidence_primary_match":exact,
        "snapshot_literal_tuple_quote_byte_start":bs if be is not None else None,"snapshot_literal_tuple_quote_byte_end":be,
        "snapshot_literal_tuple_quote_unique":be is not None,"parser_field_origins":parsed.source_fields},unit_tuple_quote=quote,
      primary_quote=redact(primary_text[:400]))

def run(gate_path:Path,queue_path:Path,target_path:Path,overlay_path:Path,out:Path)->dict[str,Any]:
    gate,qby,tby,oby,aby,paths=validate(gate_path,queue_path,target_path,overlay_path,out)
    # All snapshot paths and hashes are checked before any body is opened.
    for i,p in paths.items():
        if p is not None and sha(p)!=aby[i]["source_snapshot_sha256"]: raise ValueError(f"snapshot_hash_mismatch:{i}")
    out.mkdir(parents=True,exist_ok=False); rows=[]
    for i in sorted(qby):
        q=qby[i]; t=tby[i]; o=oby[q["observation_id"]]; a=aby[i]
        if paths[i] is None:
            rows.append(base(q,t,o,None,None,"UNRESOLVED","approved_snapshot_path_or_file_missing")); continue
        try: rows.append(adjudicate(q,t,o,paths[i].read_bytes(),a["source_snapshot_path"],a["source_snapshot_sha256"]))
        except Exception as exc:
            rows.append(base(q,t,o,a["source_snapshot_path"],a["source_snapshot_sha256"],"UNRESOLVED","source_adjudication_row_exception",error_type=type(exc).__name__))
    dest=out/"flagged_source_adjudication_v1.jsonl"
    with dest.open("x",encoding="utf-8",newline="\n") as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False,sort_keys=True,allow_nan=False)+"\n")
    counts=Counter(r["verdict"] for r in rows)
    challenge=[r["observation_id"] for r in rows if r["verdict"] not in {"SOURCE_SUPPORTED","STRUCTURAL_WARNING_ONLY"} or int(hashlib.sha256(r["observation_id"].encode()).hexdigest()[:8],16)%10==0]
    receipt={"schema_version":"avm.full-population-qa.flagged-source-adjudication.v1","status":"PASS_SOURCE_ADJUDICATION_PACKET",
      "row_count":len(rows),"verdict_counts":dict(counts),"challenge_review_ids":challenge,"challenge_review_count":len(challenge),
      "protected_target_decode_count":0,"approved_snapshot_count":len(paths),"snapshot_hash_verified_count":len(paths),
      "gate_sha256":sha(gate_path),"queue_sha256":sha(queue_path),"target_packet_sha256":sha(target_path),"current_overlay_sha256":sha(overlay_path),
      "producer_path":Path(__file__).relative_to(ROOT).as_posix(),"producer_sha256":sha(Path(__file__)),"parser_path":PARSER_PATH.relative_to(ROOT).as_posix(),"parser_sha256":sha(PARSER_PATH),
      "output_path":dest.relative_to(ROOT).as_posix(),"output_sha256":sha(dest),"allowed_verdicts":sorted(VERDICTS),"target_and_raw_text_scope":"NONPROTECTED_FLAGGED_ROWS_ONLY"}
    with (out/"flagged_source_adjudication_receipt_v1.json").open("x",encoding="utf-8") as f: json.dump(receipt,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False); f.write("\n")
    return receipt

def main()->None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gate",type=Path,required=True); p.add_argument("--queue",type=Path,required=True)
    p.add_argument("--target-packet",type=Path,required=True); p.add_argument("--current-overlay",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args(); print(json.dumps(run(a.gate,a.queue,a.target_packet,a.current_overlay,a.output_dir),ensure_ascii=False,indent=2))

if __name__=="__main__": main()
