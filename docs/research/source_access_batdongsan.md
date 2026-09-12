# Batdongsan.com.vn source access review

Review time: **2026-09-12 12:55:06 +07:00**

## URLs reviewed

- Terms of Use: <https://batdongsan.com.vn/dieu-khoan-thoa-thuan>
- Service Terms: <https://trogiup.batdongsan.com.vn/docs/dieu-khoan-su-dung-dich-vu>
- Robots: <https://batdongsan.com.vn/robots.txt>
- Robots (www host): <https://www.batdongsan.com.vn/robots.txt>

The Hanoi apartment sale search URL selected for a future smoke frame is:

<https://batdongsan.com.vn/ban-can-ho-chung-cu-tp-ha-noi>

This search URL was identified from an official indexed result but was **not
requested by this project**.

## Findings

The official agreement says users may access the website only for lawful
purposes and must not interfere with the website's operation or obstruct other
users. It also places restrictions around copying, distributing, modifying, or
commercially exploiting site content. The service terms require compliance with
the published policies and applicable law.

At the review time, direct GET requests to both robots URLs returned HTTP 403
Forbidden. A direct GET to the Terms of Use URL also returned HTTP 403 from the
current environment; the official page was separately inspected through an
indexed retrieval to confirm the relevant restrictions above.

Because robots rules could not be read and the site returned 403 to the
compliance checks, this project treats live access as **not authorized for this
smoke phase**. No CAPTCHA, authentication, proxy, retry escalation, or other
block circumvention was attempted.

## Decision

No search or detail listing request was made. The Batdongsan adapter is tested
only with sanitized local fixtures. The CLI rejects `--live` until a future
review establishes an explicit, compliant access basis and an approved request
budget.

The 403 responses did not include a usable HTML body, so no real blocked-page
body was saved. Classifier tests use minimal synthetic marker bytes and do not
contain cookies, tokens, contact details, or other PII.
