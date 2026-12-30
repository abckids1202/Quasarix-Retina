# ADR 001 · Binary research target

Date 2026-12-25

## Decision

RetinaBench V1 studies grade 0–1 versus grade 2–4 using documented source grades. Unknown, ungradable and incompatible labels are ineligible. Preserve the original grades and prior five-grade experiments. Use “lower severity” and “moderate-or-worse” for outputs.

## Rationale

Five-grade development results were around 80–81% accuracy, with substantial confusion between adjacent grades. The binary endpoint removes those within-group distinctions and can be evaluated directly using sensitivity and specificity. It changes the task, so binary and five-grade accuracy are not directly comparable.

## Consequences

Binary D5 aggregates the D2 five-grade probabilities without retraining. Binary D6 adapts the same retinal-trained backbone with a new binary head. All new outputs have separate paths. Grade 1 can contain mild disease, and grade 0 does not exclude other conditions. The endpoint omits other clinical findings, including macular edema. The system is a research and education prototype. No claim of clinical validity or patient-level independence is established.

## Alternatives

Continue five-grade optimization, or classify any DR using grade 0 versus 1–4. Both answer different questions. The selected target follows the supplied release specification. Model selection uses development data. The locked test stays unscored until the model and threshold are frozen.
