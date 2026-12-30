# Quasarix Retina

## Purpose

A private, offline-capable Windows workstation for evaluating a frozen binary retinal-image classifier. The operator imports authorized, de-identified fundus images, checks the import, runs inference, compares supplied references and exports evidence. The workstation is research software and is not a diagnostic or screening product.

## Scope

The target maps compatible reference grades 0–1 to the lower-severity class and grades 2–4 to moderate-or-worse. D6 does not predict a five-grade label. Raw sigmoid scores are uncalibrated. Unknown references remain unknown. The user must verify rights, grading conventions and cohort lineage.

## Acceptance

A local browser can run the pinned model on single and batch inputs, inspect cases and confusion cells, view measured metrics and export JSON, CSV or HTML. Model hashes and preprocessing are recorded. Historical and newly computed evidence are distinguished. The locked test is never automatically selected. Independent clinical validation remains outside this release.

