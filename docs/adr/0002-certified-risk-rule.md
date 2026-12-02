# 2. Certify the risk rule instead of tuning it

## Context
A threshold picked because it reached 98% recall on a validation set reaches less on new patients about as often as
not. In the simulation, picking by observed recall met the target in only 48% (held-out) to 85% (dev) of recertifications.

## Decision
The rule (stage-1 low and high thresholds, stage-2 clearing threshold) is chosen from a fixed grid. Each rule gets a
Clopper-Pearson lower bound on recall over clinician-labelled turns the screen never trained on, at level δ divided by
the number of rules. Among rules whose bound clears the target, the one with the fewest false escalations is used.

## Consequences
With probability at least 1 − δ the deployed recall is at or above the target, for turns distributed like the
calibration set. Turns unlike it (new phrasings, pressure turns) are not covered: the red team finds them and they
become labelled calibration data.
