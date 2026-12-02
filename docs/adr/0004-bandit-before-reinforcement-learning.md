# 4. Ship the bandit; keep fitted Q as a challenger

## Context
Call time and reminder type change attendance. Some effects are sequential (a missed call lowers the next one; a
repeated hour-before text loses force), which argues for an 8-week policy.

## Decision
Learn both from a randomised pilot: a contextual bandit (per-arm logistic) and fitted Q iteration over the eight
weeks. Estimate the bandit off-policy (IPS, SNIPS, doubly robust) before launch. Ship whichever wins on held-out
simulated patients.

## Consequences
The bandit won: fitted Q did not beat the status quo with ~7,000 pilot calls and one weak long-horizon effect. Fitted Q
stays in the codebase as a challenger for when the pilot is larger or the sequential effects are stronger.
