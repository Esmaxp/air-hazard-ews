# ADR-008: Operational purpose - one drone/bird discrimination, two products

| | |
|---|---|
| Status | Proposed (approved by owner, 2026-12-03) |
| Date | 2026-12-03 |
| Scope | What the project is *for* in aviation terms; the wording of the CLAUDE.md Mission block; what H3 and H4 now mean |
| Depends on | ADR-001 (course framing), ADR-003 (video front end; its Section 4 is unchanged), ADR-005 (visual classifier; unchanged), ADR-006 (re-plan) |
| Amends | ADR-006 Section 2 / 4d: **H4 is no longer wholly cut**, only its full form is (see Section 4). CLAUDE.md Mission (H3, H4 lines). |
| Amended by | **Section 6 (2026-12-03):** the conservative-size fallback for an unreliable class is withdrawn. ADR-010 (fixed-camera default path). |

All decisions below are [A] unless marked otherwise. They change only through a new ADR.

## 0. Why this ADR exists

On 2026-12-03 the owner asked what the project is actually *for*: "it should be something meaningful and
useful in aviation". Until now the Mission block said *how* (forecast hazards before they happen, graded
alerts, lead time at a fixed false-alert rate) but not *for whom* or *why a drone/bird classifier is in it*.
That gap showed up in practice the same day: on a real airliner video the demo drew many spurious boxes
and, later, a `bird` (measured below). A system whose purpose is vague cannot say which errors matter.

## 1. Decision: the purpose

airews is a **decision-support early-warning aid for protected low-altitude airspace** (an airport or
other protected site). Its claim is **lead time before a hazard at a controlled false-alert rate**. It is
not a detector benchmark, and mAP is not its headline.

**One drone/bird discrimination yields two products:**

| Classified as | Product | Hazard | Output |
|---|---|---|---|
| `drone` | graded intrusion alert with time-to-event | H1 (and H2, well-clear) | Advisory 60 s / Caution 30 s / Warning 10 s |
| `bird` | bird-strike advisory, **not** a drone alarm | H4 (minimal form, Section 4) | advisory only, no intrusion tier |
| anything else | tracked as an unknown target | - | still alertable from the image-plane zone, **range unknown** (Section 6; the earlier "conservative size assumption" is withdrawn) |

**H3 is therefore the central design problem, not a side metric.** The documented operational failure
mode of deployed counter-UAS at airports is alert fatigue: when birds and clutter raise drone alarms,
operators stop trusting the system. Separating drone from bird from clutter is what makes the intrusion
alert usable, and the same separation is what makes the bird advisory possible.

## 2. Required properties

1. **The aid may say "unknown target".** Calibrated confidence and explicit abstention are requirements,
   not options: a confidently wrong aid is worse than one that abstains. Abstention withholds a target's
   *name*, never the target: an unknown target is still tracked and still alertable.
2. **Detection must gate classification.** A classifier with no reject option must never be asked for a
   class on an input detection did not confirm. Evidence this is real and not hypothetical:
   - the real-trained KTH baseline calls **91% of 300 target-free noise segments `drone`, at mean
     confidence 0.83** (`docs/reports/kth-step1k-classifier.md` Section 9.2);
   - on a real airliner clip (`data/video/178999-861022061.mp4`, measured 2026-12-03, motion chain with
     the classifier only, no appearance detector) the motion chain produces **25 candidate boxes per
     frame, none on the aircraft** (the camera follows the plane, so it is static in the frame and
     background subtraction cannot see it); the visual classifier v2 rejects **91.8%** of those cloud
     crops as `background`, but **8.2% (39 of 475) survive** and are named `helicopter` 21, `airplane`
     14, `bird` 2, `drone` 2, at median confidence 0.62 and none at 0.9 or above. The COCO appearance
     detector, by contrast, boxed the airliner as `airplane` in **16 of 16** scanned frames and put **no
     box on any cloud**.
3. **Every figure is a simulation-validated method.** One real-radar-trained classifier arm (KTH, SC3).
   Never field performance. Detection and early warning for civil airspace protection only; no
   engagement, targeting or neutralization logic, ever.

## 3. What this does not change

- **The truth firewall** (CLAUDE.md rule 3) and the test-data discipline (rule 11): thresholds are chosen
  on validation data and then frozen. In particular, **no threshold is to be chosen from the airliner
  clip above**: it is a `test`-role clip in `docs/data_cards/video_set.md`, and it was read here only to
  *diagnose*, never to tune.
- **ADR-003 Section 4:** the KTH micro-Doppler classifier is still never applied to video. Video-sourced
  tracks get the visual (RGB) classifier's class, or `unknown`.
- **ADR-005:** the visual classifier, the radar re-render and the `[A]` size table are unchanged by this
  ADR. (A class choice still keys the size table, so a wrong class is a range error into the simulated
  radar chain: `airplane` 35.0 m against `bird` 0.3 m is a ~117x size error. That is exactly why
  a guessed class must never set the range. ~~Abstention falls back to the conservative 0.5 m `drone` size~~
  **withdrawn, see Section 6**: that fallback was measured to be wrong.)
- **Owner decisions of 2026-12-02:** AOD-4-trained models are local-course-use only (the GitHub
  repository is public and `models/` is git-ignored, so weights must stay untracked); v2 ships with the
  capture-session-leakage caveat and is quoted as 0.911 +- 0.003 (n=2).

## 4. H4: what is and is not now in scope

ADR-006 (2026-12-01) kept H4 in the cut list. The owner has now chosen "both products from one
classifier", which reverses that **in part**, and the schedule has **no buffer** (ADR-006 Section 4b), so
the reversal is bounded on purpose:

- **In scope (minimal H4):** a `bird` track that enters the protected volume produces a *bird-strike
  advisory* in the alert panel, distinct from an intrusion alert and never carrying a drone tier. It reuses
  the existing risk engine and zone, so it is a labelling and routing change, not a new model.
- **Still cut (full H4):** a corridor/approach-path model, flock behaviour (scenario family S7), bird
  densities or seasonal statistics, and any claim about bird-strike *probability*. Those stay on the
  scope-cut ladder, rung 1.

**Status of the implementation at the time of writing: not built.** Today `H1_ENTITY_CLASSES ==
{"drone"}` (`src/airews/scenario/video_adapter.py`) blocks automatic H1 labels for birds, and the
image-plane risk engine is class-agnostic. No bird-strike advisory exists in code yet. This ADR records
the intent and the boundary; it is not evidence of a delivered feature.

## 5. Reverse if

- A Phase C/D slip makes the minimal H4 unaffordable: drop it first (rung 1), keep the drone product and
  the abstention property. The purpose statement above still holds with a single product.
- The bird advisory cannot be given a defensible false-alert measurement: then report it as a
  demonstration only and make no rate claim for it.

## 6. Amendment, 2026-12-03: an unreliable class gets no range, not a default size

**What changed.** Sections 1 and 3 said an unknown or abstained target falls back to the conservative
0.5 m `drone` size so it can still be alerted. That is withdrawn.

**Why (measured).** The size sets the range through the pinhole model
(`range = real_size * focal / apparent_px`). With class `None` the 0.5 m fallback put a real drone clip's
simulated target at **0-46 m** in a 1,000 m grid, while the class-keyed sizes (airplane 35 m, helicopter
12 m, drone 0.5 m, bird 0.3 m) differ by up to ~117x. A default size is a guess presented as a range,
which this ADR and ADR-005 both say must not happen.

**Rule now.** Was implemented in `stream/session.py` (`RANGE_UNKNOWN`) with the test
`test_range_unknown_when_the_tracked_class_is_not_reliable`; **both were removed 2026-12-03 with the
old interface (ADR-010 amendment)**; the rule stands as policy for any future path that derives range from a class. When the tracked object's class is not
reliable the simulated-radar chain receives **no observation**, the UI says "menzil bilinmiyor", and any
alert comes from the image-plane protected zone (`video/risk.py`; on the fixed-camera path
`detect/warning.py`: an unknown class in the zone raises UYARI at most, never ALARM). Abstention still
withholds only the *name*: the target stays tracked and alertable.

**Reverse if.** A class-independent range estimate becomes available (a calibrated camera with a known
focal length and a measured ground plane, or a second sensor); then range may be reported for unknown
classes together with its uncertainty.
