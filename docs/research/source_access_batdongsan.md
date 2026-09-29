# Batdongsan.com.vn source access review

Current review timestamp: **2026-09-22** (`Asia/Ho_Chi_Minh`).

Current decision: **GO_WITH_CONSTRAINTS**

Previous access reviews are retained below as historical evidence. In particular, the earlier `NO-GO` decision reflected the information available before explicit owner authorization was documented in the project.

This document is an access/compliance gate for the research project. It is not legal advice.

---

## Current authorization update

### Authorization basis

The project has received explicit authorization from **Nguyễn Duy Tân**, identified by the project owner as the **website owner**, to collect publicly available real-estate information from Batdongsan.com.vn for non-commercial research and machine-learning development.

The authorization covers automated collection of publicly visible information required for the project, subject to reasonable request rates and without intentionally disrupting normal website operation.

Authorization record:

* **Authorizing person:** Nguyễn Duy Tân
* **Role/authority:** Website owner
* **Authorization method:** Direct personal authorization; exact communication channel was not recorded
* **Authorization date:** Granted prior to this review; exact date was not recorded
* **Purpose:** Non-commercial research and machine-learning development
* **Approved data scope:** Publicly visible real-estate listing and project information required by the project

The project should retain any later written confirmation, message, email, or other authorization record if one becomes available.

---

## Current approved scope

Within the authorization described above, the project may collect publicly visible information from:

### Apartment listing category pages

Including information required to discover apartment-for-sale listings, such as:

* listing identifiers;
* listing URLs;
* pagination/category metadata;
* project references;
* location/category information.

### Individual apartment listing pages

Including publicly visible fields such as:

* asking price;
* area;
* bedrooms;
* bathrooms;
* project;
* province/city;
* district;
* ward;
* address;
* floor;
* building/tower;
* legal status;
* furniture;
* house orientation;
* balcony orientation;
* title;
* description;
* posting date;
* publicly exposed coordinates;
* listing identifiers and URLs;
* non-sensitive structured attributes required for parsing and reproducibility.

Raw HTML or equivalent page snapshots may be retained internally when needed for:

* parser reproducibility;
* data-quality analysis;
* provenance;
* replay;
* audit;
* research validation.

### Apartment project pages

Publicly visible project information may be collected when needed for project enrichment, including:

* project name and aliases;
* source project ID;
* developer;
* project address;
* handover/completion information;
* number of towers/buildings;
* number of floors where available;
* project scale;
* unit count where available;
* parking information;
* publicly described internal amenities;
* project coordinates;
* other non-sensitive project metadata relevant to the research.

---

## Research purpose

The collected information is used for a non-commercial research and machine-learning project involving:

* real-estate data acquisition;
* data-quality engineering;
* listing classification;
* project canonicalization;
* entity resolution;
* duplicate/repost detection;
* geographic enrichment;
* property/project information integration;
* temporal listing analysis;
* comparable-property analysis;
* automated valuation modelling;
* model validation and error analysis.

The current research focus is apartment-for-sale data.

---

## Collection restrictions

Authorization does not remove the project's obligation to operate conservatively.

The project will:

* collect only information relevant to the research;
* avoid collecting unnecessary personal or sensitive information;
* avoid unnecessary phone-number/email harvesting;
* use conservative request rates;
* limit concurrency;
* use bounded retries;
* use checkpoints and local caching to avoid unnecessary repeat requests;
* preserve successfully collected snapshots instead of repeatedly fetching the same resource;
* stop or reduce requests when persistent operational problems occur;
* maintain provenance for collected data;
* separate raw immutable data from processed datasets;
* retain failure/access diagnostics for audit purposes.

The project must not intentionally impose unreasonable or disproportionate load on the service.

---

## Technical access-control policy

Explicit owner authorization changes the compliance basis of the project, but technical access signals must still be handled conservatively.

An HTTP status code alone does not determine whether a browser-rendered page is usable.

For example, a response may report HTTP 403 while the final rendered DOM still contains:

* the expected page title;
* valid apartment listing cards;
* genuine listing URLs;
* normal category structure;
* no visible blocking challenge.

Such a page may be classified by the crawler as:

`VALID_WITH_HTTP_WARNING`

provided that the final rendered content is normal and collection remains within the authorized scope.

By contrast, a response should be treated as blocked when evidence includes conditions such as:

* HTTP 403 combined with an unusable final DOM;
* zero expected listing cards;
* zero valid listing URLs;
* visible challenge/interstitial;
* explicit access-denial content;
* repeated system-wide access failure;
* unhealthy category structure.

Such cases should be classified as:

`BLOCKED`

or an equivalent partition-level blocked state.

The crawler should then:

* stop or safe-stop the affected partition;
* persist the checkpoint;
* avoid uncontrolled retries;
* continue other independent partitions only when safe;
* retain evidence of the block.

Authorization is not a reason to ignore operational access failures.

---

## CAPTCHA and challenge handling

The project does not require or authorize uncontrolled CAPTCHA solving or aggressive circumvention of technical protections.

When a challenge/interstitial prevents access to the actual content:

* do not repeatedly hammer the endpoint;
* do not run unbounded retries;
* record the event;
* safe-stop or defer the affected partition.

A challenge indicator in metadata alone does not necessarily mean the final browser DOM is blocked. The final rendered page must be evaluated using the project's health/classification rules.

---

## Request-budget principles

Exact request timing may be configured by the crawler, but the following principles apply:

* low concurrency;
* conservative delays;
* bounded retry count;
* checkpoint/resume rather than restarting collection;
* no deliberate repeated download of completed listing IDs;
* local replay for parser development whenever possible;
* offline processing preferred for quality analysis, GEO enrichment, entity resolution, and modelling.

If collection starts generating persistent errors, rate limits, access blocks, or abnormal site behavior, the crawler should reduce activity or safe-stop.

---

## Data handling

Raw collected data should be treated as research source material and stored internally with appropriate provenance.

The project should maintain:

* source URL;
* source listing/project ID;
* crawl timestamp;
* first-seen/last-seen timestamps where applicable;
* response/snapshot hashes;
* parser version;
* dataset version;
* quality flags;
* extraction provenance.

Raw source data must remain immutable once stored.

Processed datasets may be regenerated from raw snapshots as parser and quality logic improve.

---

## Personal and sensitive information

The project does not require personal contact information to build the intended AVM.

Therefore the data pipeline should avoid unnecessary collection or modelling of fields such as:

* personal phone numbers;
* private email addresses;
* private account information;
* unrelated personal identifiers.

If such information appears incidentally in raw publicly visible content, it should not automatically become a modelling feature.

---

## Current decision

Based on the explicit owner authorization documented above, the previous project-level `NO-GO` decision is superseded for the approved research scope.

Current decision:

**GO_WITH_CONSTRAINTS**

Permitted live acquisition includes:

* apartment-for-sale category discovery;
* apartment listing detail collection;
* apartment project-page collection;
* publicly visible structured and textual information relevant to the project.

This permission remains subject to the collection restrictions and operational safeguards documented above.

A materially broader collection purpose or substantially different data scope should trigger a new access review.

---

# Historical access reviews

The sections below are intentionally retained.

They document why live acquisition was previously classified `NO-GO` before explicit authorization was documented.

Historical findings remain technically useful, particularly as evidence of Cloudflare/HTTP behavior and as justification for conservative request handling.

---

## Historical review — 2026-09-14

Latest historical review timestamp: **2026-09-14T17:08:39+07:00** (`Asia/Saigon`).

The preceding historical review was performed on **2026-09-12T14:30:46+07:00**.

This historical review was an access/compliance gate only. No listing detail page was requested.

---

## Historical access recheck

The candidate Hanoi apartment category was requested once using the project's ordinary HTTP client and an explicit research User-Agent.

It returned HTTP 403.

No category HTML, listing card, or detail HTML was collected.

No browser rendering, stealth mode, CAPTCHA handling, cookies, proxy, or retry was used during that specific review.

| Purpose                       | URL                                                          | Observation                                                |
| ----------------------------- | ------------------------------------------------------------ | ---------------------------------------------------------- |
| Robots policy                 | https://batdongsan.com.vn/robots.txt                         | HTTP 403 Forbidden. Robots directives were not observable. |
| Robots policy, `www` host     | https://www.batdongsan.com.vn/robots.txt                     | HTTP 403, redirected to the canonical host.                |
| Terms / access restrictions   | https://trogiup.batdongsan.com.vn/docs/dieu-khoan-thoa-thuan | HTTP 200; official agreement inspected.                    |
| Published policies index      | https://trogiup.batdongsan.com.vn/docs/quy-dinh-chinh-sach   | HTTP 200; official policy index inspected.                 |
| Hanoi apartment sale category | https://batdongsan.com.vn/ban-can-ho-chung-cu-tp-ha-noi      | HTTP 403 Forbidden. No category response was retained.     |

Under the information available at that time, the result triggered an immediate historical **STOP** under the project's access gate.

The project treated the 403 as an access-control signal and did not attempt to work around it during the review.

The Terms page stated that users must use the site lawfully and not use devices, software, processes, or other means to interfere with site operation or impose an unreasonable or disproportionate load.

It also reserved technical barriers against unauthorized access and restricted copying, distribution, modification, and commercial exploitation of content.

At the time, these rules reinforced the conservative decision to stop after the 403.

They were not interpreted as legal advice or as a blanket conclusion about every form of automation.

---

## Historical checked URLs

| Purpose                   | URL                                                               | Observation                                                                                             |
| ------------------------- | ----------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| Robots policy             | https://batdongsan.com.vn/robots.txt                              | Direct GET returned HTTP 403 and a Cloudflare challenge/interstitial instead of robots rules.           |
| Robots policy, `www` host | https://www.batdongsan.com.vn/robots.txt                          | A prior check in the same review cycle returned HTTP 403.                                               |
| Terms of Use              | https://batdongsan.com.vn/dieu-khoan-thoa-thuan                   | Official terms page inspected; direct command-line access from that environment also returned HTTP 403. |
| Service Terms             | https://trogiup.batdongsan.com.vn/docs/dieu-khoan-su-dung-dich-vu | Official service terms inspected.                                                                       |

The candidate Hanoi apartment sale category was:

https://batdongsan.com.vn/ban-can-ho-chung-cu-tp-ha-noi

It had been identified from an official indexed result.

In the historical recheck it was requested once and returned HTTP 403.

---

## Historical robots findings

The response for `/robots.txt` was not a robots file.

It returned HTTP 403 with the response header:

`Cf-Mitigated: challenge`

and a Cloudflare interstitial titled:

`Just a moment...`

requiring JavaScript and cookies.

Consequently, no actual:

* `User-agent`
* `Allow`
* `Disallow`

directives could be inspected.

The historical review therefore could not determine robots directives for either:

* `/ban-can-ho-chung-cu-tp-ha-noi` category paths; or
* Batdongsan detail paths ending in an exposed `-pr<id>` listing identifier.

The interstitial's own `noindex,nofollow` metadata applied to the challenge page and was not interpreted as the site's robots policy.

During that historical review, the challenge was not executed or bypassed, and no alternate identity, browser automation, cookie/session, proxy, or CAPTCHA handling was attempted.

---

## Historical terms restrictions relevant to automated access

The Terms of Use reviewed at the time stated that access must be for lawful purposes and subject to applicable rules and policies.

The terms prohibited activities including:

* using devices, software, processes, or other means to interfere or attempt to interfere with proper site operation;
* imposing a load or traffic level considered unreasonable or disproportionate;
* obstructing other users' access;
* violating applicable provider rules, policies, or guidelines.

The Terms also reserved the right to use technical barriers against unauthorized access.

They additionally restricted copying, transmitting, distributing, publishing, modifying, or commercially exploiting content, while describing limited reasonable copying for access/viewing and internal use.

The service terms also required compliance with published policies and applicable law.

At the time of the historical review, **no explicit permission for this project's automated collection had been documented**.

That absence of documented permission was a major reason for the historical conservative decision.

---

## Historical decision: NO-GO for live acquisition

At the time of the historical review, a tiny live smoke crawl was classified as **not permissible under the then-observable project constraints**.

The reasoning was:

* actual robots directives were unknown rather than demonstrably `Disallow`;
* the server actively denied the request with an anti-bot challenge;
* no explicit project authorization had yet been documented;
* continuing from that environment appeared to require working around an access-control mechanism.

Therefore the historical decision was:

**NO-GO**

At that time:

* live category/detail acquisition was not permitted by the project's internal gate;
* live Task 02 was stopped;
* fixture-only adapter development and offline tests remained acceptable;
* no live request budget was proposed while the gate remained `NO-GO`.

---

## Historical uncertainty and conditions for reconsideration

The historical review explicitly stated:

* The underlying robots file might contain more permissive or more restrictive rules, but it was not observable from that client.
* A 403 challenge was not itself a robots `Disallow` directive, but it represented a clear technical denial for the access method used in that review.
* Terms or access behavior might change and should be rechecked at the time of a future proposal.
* The decision could be reconsidered after obtaining explicit permission, an approved API/data-access route, or a directly readable robots policy plus a documented lawful access basis and request budget.

That reconsideration condition has now been satisfied through the explicit owner authorization documented at the beginning of this file.

---

# Current supersession note

The historical `NO-GO` decision is retained for auditability but is **not the current project decision**.

The current authorization basis is direct permission from:

**Nguyễn Duy Tân — website owner**

for the non-commercial research scope documented above.

Therefore the active access state is:

**GO_WITH_CONSTRAINTS**

Historical 403/challenge observations remain relevant as technical reliability signals.

They should continue to influence:

* retry limits;
* checkpoint behavior;
* partition-level safe stops;
* request pacing;
* health classification;
* crawler monitoring.

They no longer, by themselves, constitute the project's authorization basis for prohibiting all live acquisition within the approved scope.

---

## Re-review triggers

A new access/compliance review should be performed if any of the following materially changes:

* ownership/authorization status;
* research purpose;
* data category;
* requested access scope;
* collection rate/concurrency;
* site access policies;
* source terms;
* API availability;
* persistent access-control behavior;
* intended redistribution or commercial use
