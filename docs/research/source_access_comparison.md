# Alternative source access comparison

Checked at `2026-09-12T14:36:33+07:00`
(`2026-09-12T07:36:33Z`). This is a technical access gate, not legal advice.
The review used a transparent project User-Agent, no login, no supplied
cookies, no CAPTCHA interaction, and no attempt to evade controls.

| Source | Inventory usefulness | robots/access | Terms risk | Replayable content | Smoke feasibility | Verdict |
|---|---|---|---|---|---|---|
| Mogi.vn | Strong: a dedicated Hanoi apartment-sale category exposed 15 listing references in the checked response | `robots.txt` allows `/` and does not disallow the selected category/detail paths; category and one detail returned `200` | Medium: Terms prohibit unapproved commercial use, but contain no explicit automated-access ban found in this review | Yes: server-returned detail HTML contained title, listing ID, Open Graph metadata and JSON-LD | Feasible only as a tiny, non-commercial, sequential manual smoke | **GO (conditional); selected** |
| NhaTot / Chợ Tốt Nhà | Potentially strong | General robots group allows most public paths, but the homepage returned `403` to the transparent User-Agent; `robots.txt` also states `ai-train=no` and blocks named AI crawlers | High: the official rules prohibit unauthorized copying/distribution, while the machine-readable AI-training preference conflicts with planned downstream ML use | Not established without crossing the access block | Not feasible conservatively | **NO-GO** |
| Homedy | Useful public real-estate inventory, but not shown to be better than Mogi for this frame | General robots group allows `/`; the rules page returned `200` | High: the published operating rules say Homedy is only for personal use; a research dataset is not clearly personal use | Server-rendered HTML is accessible | Technically possible, contractually too uncertain without permission | **NO-GO** |

## Checked URLs and observations

- Mogi: `https://mogi.vn/robots.txt`,
  `https://trogiup.mogi.vn/dieu-khoan-su-dung/`,
  `https://mogi.vn/ha-noi/mua-can-ho-chung-cu`, and one category-linked detail
  URL ending in `-id22752905`.
- NhaTot: `https://www.nhatot.com/robots.txt` and
  `https://www.nhatot.com/` (the latter returned `403`; direct checks stopped).
  The official rules were then inspected through their search-indexed copy at
  `https://trogiup.chotot.com/nguoi-ban/quy-che-hoat-dong-website-cung-cap-dich-vu-thuong-mai-dien-tu-nhatot-com/`.
- Homedy: `https://homedy.com/robots.txt` and
  `https://homedy.com/quy-che-hoat-dong`.

Search-engine discovery was used only to locate official policy/category URLs;
the access verdicts above rely on the directly checked official resources.
The direct gate used four requests to Mogi, two to NhaTot, and two to Homedy;
none retried.

## Discovery and rendering notes

- Mogi returned listing anchors and IDs in the category HTML and meaningful
  Open Graph/JSON-LD detail HTML without login. The initial adapter deliberately
  ignores later-page controls and accepts only page 1.
- NhaTot's robots file disallows several query-based pagination/filter forms,
  including `*page=`. Category mechanics, login requirements, and detail
  rendering were not probed after the `403` access signal.
- Homedy's policy pages were server-rendered, but listing discovery/detail
  replay was intentionally not probed after the personal-use restriction made
  the source a Terms-level NO-GO.

## Selection

Mogi is the only candidate that passed both layers needed for a tiny smoke:
the relevant public paths are not excluded by `robots.txt`, and a transparent
client received replayable HTML without login or an interstitial. Selection is
limited to non-commercial acquisition research. It is not approval for scaled
collection, republication, contact-data collection, or production crawling.
