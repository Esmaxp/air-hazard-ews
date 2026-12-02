"""airews.microdoppler (see CLAUDE.md ownership table) -- deliberately empty.

Owner: `microdoppler-sim`, which has not been dispatched. This package is the
place for the signal-level micro-Doppler simulator (PRF sampling, rotor-tip
aliasing, antenna-scan amplitude modulation) planned as Step 2.

**Why it is empty, and what that costs:** the 2026-12-01 sprint decision
(ADR-005) cut Step 2, and the post-sprint re-plan (ADR-006) did not revive it
within the 2026-12-08 deadline. The consequence is a *reported gap*, not a
silent one: SC3 asks for the drone/bird classifier's **real-trained,
synthetic-only and mixed** arms side by side, and the last two arms need the
simulator that would live here. Those arms are therefore recorded as "not
run" wherever SC3 is reported -- never estimated, never filled in from the
real-trained arm (CLAUDE.md rule 10: no claim without evidence).

Do not delete this package to tidy the tree: an empty directory with this
note is a visible open item, while no directory at all would quietly erase
the gap from the architecture.
"""
