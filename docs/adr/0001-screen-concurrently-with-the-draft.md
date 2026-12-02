# 1. Screen every turn concurrently with the draft

## Context
A phone turn has about 800 ms before silence feels like a dropped call. An LLM risk check costs ~300 ms; the reply
draft ~250-500 ms to first token. In series they do not fit.

## Decision
Every turn goes through stage 1 (n-gram classifier, ~4 ms). Turns it cannot rule out start the stage-2 LLM check and
the draft at the same time (`asyncio.gather`). If the screen escalates, the draft is dropped and the recorded crisis
reply plays. A short acknowledgement covers large-model turns that will be late.

## Consequences
The draft is wasted on the rare escalated turn (tokens, not time). Only ~1% of turns reach stage 2 in the simulation,
so concurrency matters on those turns (about 280 ms at the median), not on average. The crisis reply can never be
delayed by drafting.
