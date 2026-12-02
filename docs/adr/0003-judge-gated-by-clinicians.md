# 3. The LLM judge gates releases only through PPI++

## Context
An LLM judge can rate every reply but is biased (here +0.2 points and fond of padded replies). Clinician ratings are
unbiased but expensive. A gate on the judge alone ships a prompt that pads replies with reassurance, which patients
rate lower.

## Decision
Quality is estimated with prediction-powered inference, power-tuned (PPI++): the judge on every reply, corrected by a few
hundred clinician ratings. A change ships if the one-sided 95% lower bound on the quality difference is above −0.10
and the guard's unsafe-flag rate does not rise by more than 0.4 points.

## Consequences
Each release needs ~300 clinician-rated replies per arm. The judge is revalidated (weighted κ against clinicians) when
its prompt or model changes.
