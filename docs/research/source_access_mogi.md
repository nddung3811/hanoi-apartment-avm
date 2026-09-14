# Mogi source-access gate

## Decision

**GO, conditional, for one tiny non-commercial manual smoke only.**

Checked at `2026-09-12T14:36:33+07:00`
(`2026-09-12T07:36:33Z`). This is a technical access assessment, not legal
advice. Recheck before any later audit or larger collection.

## URLs checked

- `https://mogi.vn/robots.txt`
- `https://trogiup.mogi.vn/dieu-khoan-su-dung/`
- `https://mogi.vn/ha-noi/mua-can-ho-chung-cu`
- `https://mogi.vn/quan-cau-giay/mua-can-ho-chung-cu/gia-dinh-can-ban-chcc-cao-cap-toa-trung-yen-1-trung-kinh-hn-id22752905`

The detail URL was obtained from the checked category page. No seller contact
fields were extracted or retained in research documentation or fixtures.

## robots.txt findings

The `User-agent: *` group says `Allow: /` and disallows several paths including
`/trang-ca-nhan/`, `/api/`, `/template/`, `/MarketPrice/`, and `/Property/`, plus
selected tracking-query patterns. The chosen lowercase category and detail
paths do not match those exclusions. No crawl delay is declared.

## Terms findings and uncertainty

The current Mogi Terms page states that using any part of Mogi for a commercial
purpose or on behalf of a third party requires written permission. The review
did not find an explicit clause naming robots, spiders, crawlers, scraping, or
automated collection. This project is therefore assumed to be non-commercial
research for this smoke only.

That absence is not affirmative permission. Listing content is user-provided
and may carry rights belonging to Mogi or listing authors. Raw responses remain
private, local research artifacts and must not be committed or republished. If
the project becomes commercial, collection scales up, or Terms/robots change,
live acquisition must stop pending a new review and possibly written consent.

## Technical access observations

- Category: `200`, `text/html`, server-returned HTML with 15 distinct listing
  URLs carrying numeric `-id...` suffixes.
- One detail: `200`, `text/html`, about 85 KB, with the URL listing ID, Open
  Graph metadata and two JSON-LD blocks. This is sufficient to preserve and
  replay for a future parser.
- The detail HTML referenced CAPTCHA-related code, but the returned document
  itself was a complete listing rather than a CAPTCHA/interstitial. Validation
  therefore requires page-level block signals and must not classify a passive
  CAPTCHA script reference alone as a block.
- No login was required. No inaccessible JS/API endpoint was needed for the
  acquisition smoke.

## Exact smoke frame

- Scope: Hanoi apartment sales only.
- Discovery: exactly 1 category page.
- Detail cap: maximum 5 pages in the approved smoke command. The separate,
  manually scheduled acquisition-audit runner has a hard cap of 30.
- Requests: at most 6 HTTP attempts per manual run; retries disabled.
- Concurrency: none.
- Delay: 5 seconds by default and never below 3 seconds in live CLI mode.
- Identity: explicit configurable User-Agent.
- Invocation: manual `--live` only; tests are socket-blocked and fixture-only.
- Stop rule: stop immediately if discovery is invalid or any detail is
  classified `block_or_interstitial`; never solve or bypass a challenge.

Approved command:

```bash
python scripts/smoke_crawl.py --source mogi --live --max-pages 1 --max-details 5 --delay-seconds 5
```

## Manual smoke result

Run completed at `2026-09-12T14:43:09+07:00`
(`2026-09-12T07:43:09Z`) with `--max-details 3` and a five-second delay.
Exactly four requests were made: one category and three detail pages. All four
returned `200` HTML. The category classified `valid_discovery_page`; all three
details classified `valid_listing`; no block, interstitial, soft 404, HTTP
failure, or network failure was observed.

The detail IDs were `22752905`, `22750972`, and `22752812`, each agreeing with
the numeric suffix in its URL and returned HTML. All three raw bodies were
stored at content-addressed paths and replayed byte-for-byte successfully.
The responses did not expose any of the selected non-sensitive headers
(`ETag`, `Last-Modified`, `Content-Length`, `Retry-After`), so their selected
metadata field is null. No unselected headers were persisted.

Exact smoke URLs:

1. `https://mogi.vn/ha-noi/mua-can-ho-chung-cu`
2. `https://mogi.vn/quan-cau-giay/mua-can-ho-chung-cu/gia-dinh-can-ban-chcc-cao-cap-toa-trung-yen-1-trung-kinh-hn-id22752905`
3. `https://mogi.vn/quan-ba-dinh/mua-can-ho-chung-cu/gia-hap-dan-chcc-toa-c7-giang-vo-sat-ho-giang-vo-va-tt-vincom-can-goc-id22750972`
4. `https://mogi.vn/quan-nam-tu-liem/mua-can-ho-chung-cu/ban-can-ho-115m2-tai-du-an-chung-cu-c37-bo-cong-an-so-17-pho-to-huu-id22752812`

## Bounded audit extension

The later acquisition audit remains non-commercial and manual. It defaults to
one discovery page and 20 details, permits at most two pages and 30 details,
uses no retries or concurrency, and retains the minimum three-second delay.
Multiple small runs across different times/days are required; these limits do
not authorize deep pagination or scaled collection.

## Day-one semantic-audit recheck

Rechecked at `2026-09-14T10:29:33+07:00`
(`2026-09-14T03:29:33Z`) before the proposed 100–200-listing batch:

- `https://mogi.vn/robots.txt` still declares `User-agent: *`, `Allow: /`, and
  the same exclusions listed above. One access-check request was made; no
  listing path was requested.
- `https://trogiup.mogi.vn/dieu-khoan-su-dung/` still states that commercial or
  third-party use requires written permission and still does not provide
  affirmative permission for automated bulk collection.

Verdict: the existing bounded audit remains **GO** at no more than two
discovery pages and 30 details per manually invoked run. A 100–200-listing
same-day collection would require deeper pagination or repeated runs used to
circumvent the documented cap, so it is **NO-GO without a new permission/access
decision**. Semantic parser development may proceed from existing raw payloads,
fixtures, and at most one ordinary bounded audit. No CAPTCHA, login, API,
blocked path, or access-control mechanism may be used.

## Category snapshot smoke recheck

Rechecked immediately before the category smoke at
`2026-09-14T14:28:37+07:00`. The exact access URLs were:

- `https://mogi.vn/robots.txt`
- `https://trogiup.mogi.vn/dieu-khoan-su-dung/`

The robots response was `200` and continued to allow `/`; neither the selected
category path nor its `?cp=2` pagination form matched the listed disallowed
paths. The Terms page still contains the commercial/third-party written
permission restriction. This remains a conditional research-only GO, not
affirmative permission for scaled automated collection.

The bounded smoke then requested only these two category URLs, sequentially,
with a five-second delay and no detail requests:

1. `https://mogi.vn/ha-noi/mua-can-ho-chung-cu`
2. `https://mogi.vn/ha-noi/mua-can-ho-chung-cu?cp=2`

Both returned `200` HTML and no block/interstitial signal. No page 3 or detail
page was requested. The full evidence is in
`docs/research/mogi_category_smoke_20260914.md`.

## Owner-approved bounded MVP collection

The project owner has confirmed that this project is personal, educational,
non-commercial research and is not acting for a third party or redistributing
data as a service. Under that explicit decision, the absence of an affirmative
automated-collection permission clause is not treated as a stop condition by
itself. The robots and Terms restrictions above still apply, and any explicit
server stop signal remains an immediate stop condition.

The first bounded MVP run used the owner-approved frame: 20 sequential Hanoi
apartment-sale category pages, a hard cap of 300 unique source IDs, five-second
delay, no concurrency, no retries, no proxy rotation, no CAPTCHA handling, and
no detail requests during category collection. It completed with 20 valid
category responses and 300 unique IDs. The subsequent stratified validation
used 30 detail snapshots and made 10 new detail requests, also without a block
or access-control signal. Full metrics are in the generated local report
`reports/mogi_mvp_collection_20260914T080610Z.json`.

## MVP collection pre-flight gate

Rechecked on `2026-09-14T14:38:45+07:00` before the proposed first
300-listing collection. The gate request to
`https://mogi.vn/ha-noi/mua-can-ho-chung-cu` returned `200` HTML, approximately
97,806 bytes, with no observed block/interstitial marker. Robots and Terms
were also rechecked during this gate; the selected category path remains
allowed by robots, while the Terms page continues to restrict commercial or
third-party use without written permission and does not provide affirmative
permission for automated collection.

The requested MVP would require about 20 sequential category requests and is
a material expansion beyond the currently documented tiny manual smoke. The
technical response is accessible, but the compliance decision is therefore
**NO-GO for the 300-listing collection under the current gate**. No category
batch was collected, no detail validation requests were made, and no generated
MVP dataset was created. A new explicit access/permission decision is required
before moving from smoke to collection.
