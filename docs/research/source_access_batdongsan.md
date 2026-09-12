# Batdongsan.com.vn source access review

Review timestamp: **2026-09-12T14:30:46+07:00** (`Asia/Saigon`)

This is an access/compliance gate only. No category page or listing detail page
was requested during this review.

## Checked URLs

| Purpose | URL | Observation |
| --- | --- | --- |
| Robots policy | <https://batdongsan.com.vn/robots.txt> | Direct GET returned HTTP 403 and a Cloudflare challenge/interstitial instead of robots rules. |
| Robots policy, `www` host | <https://www.batdongsan.com.vn/robots.txt> | A prior check in the same review cycle returned HTTP 403. |
| Terms of Use | <https://batdongsan.com.vn/dieu-khoan-thoa-thuan> | Official terms page inspected; direct command-line access from this environment has also returned HTTP 403. |
| Service Terms | <https://trogiup.batdongsan.com.vn/docs/dieu-khoan-su-dung-dich-vu> | Official service terms inspected. |

The candidate Hanoi apartment sale category for a future, separately approved
smoke test would be:

<https://batdongsan.com.vn/ban-can-ho-chung-cu-tp-ha-noi>

It was identified from an official indexed result and was **not requested by
this project during this gate**.

## Robots findings

The response for `/robots.txt` was not a robots file. It was HTTP 403 with the
response header `Cf-Mitigated: challenge`, served by Cloudflare, and an
interstitial titled `Just a moment...` requiring JavaScript and cookies.

Consequently, no actual `User-agent`, `Allow`, or `Disallow` directives could
be inspected. In particular, this review cannot determine robots permission
for either:

- `/ban-can-ho-chung-cu-tp-ha-noi` category paths; or
- Batdongsan detail paths ending in an exposed `-pr<id>` listing identifier.

The interstitial's own `noindex,nofollow` metadata applies to the challenge
page; it must not be interpreted as the site's robots policy. The challenge was
not executed or bypassed, and no alternate identity, browser automation,
cookie/session, proxy, or CAPTCHA handling was attempted.

## Terms restrictions relevant to automated access

The Terms of Use state that access must be for lawful purposes and subject to
applicable rules and policies. They prohibit:

- using devices, software, processes, or other means to interfere or attempt to
  interfere with proper site operation;
- imposing a load or traffic level that Batdongsan considers unreasonable or
  disproportionate;
- obstructing other users' access; and
- violating applicable provider rules, policies, or guidelines.

The Terms reserve the right to use technical barriers against unauthorized
access. They also restrict copying, transmitting, distributing, publishing,
modifying, or commercially exploiting content, while describing limited
reasonable copying for access/viewing and internal use. The service terms also
require compliance with published policies and applicable law.

No explicit permission for automated collection was found in the reviewed
terms. This is a technical project review, not legal advice.

## Decision: NO-GO for live acquisition

A tiny live smoke crawl is **not permissible under the currently observable
constraints from this environment**. Although the actual robots directives are
unknown rather than demonstrably `Disallow`, the server actively denies the
robots request with an anti-bot challenge. Proceeding would require defeating
or working around an access control, which this project will not do.

Therefore:

- live category/detail acquisition must not proceed;
- Task 02 cannot safely continue in live mode;
- fixture-only adapter development and offline tests remain acceptable; and
- no live request count or delay is proposed while this gate is NO-GO.

## Uncertainty and conditions for reconsideration

- The underlying robots file may contain more permissive or more restrictive
  rules, but it was not observable from this client.
- A 403 challenge is not itself a robots `Disallow` directive; it is still a
  clear technical denial for the current access method.
- Terms or access behavior may change and should be rechecked at the time of any
  future proposal.
- The decision could be reconsidered only after obtaining explicit permission,
  an approved API/data-access route, or a directly readable robots policy plus
  a documented lawful access basis and request budget.
