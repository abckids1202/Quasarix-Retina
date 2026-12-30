# D12 review and E strategy · 2026-12-26

## Decision

Keep D6 as the provisional binary research baseline. **NO-GO** for scaling D12. **GO** for an optional, bounded E1 source-weighted pilot and a source-label review. E1 has passed a disposable smoke test. Its pilot has not been launched and its benefit is unknown.

## D12 results

D12 completed one 2,049-image ordinal pass and scored 6,616 development images. Its full-development accuracy at 0.5 was 91.63%, sensitivity 76.29%, specificity 96.63% and AUC 0.95576. D6 at 0.5 scored 91.67%, 78.69%, 95.91% and 0.95631. D12 had 554 errors versus 551 for D6. These are reused image-level development results.

At descriptively matched 95.03% check specificity, D12 detected 468/615 grade 2 images, fine384 detected 471/615 and D6 detected 470/615. The paired D12-minus-fine384 grade 2 interval was −2.50 to +0.67 pp. AUC delta was −0.00043. At separately calibration-selected thresholds, D12 made 283 check errors versus 278 for fine384 and 275 for D6. D12 failed the grade 2, AUC-point and error-count gates. Matching specificity on check labels is descriptive only.

[D12 versus fine384](../artifacts/audits/binary-d12-20261226/d12-vs-fine384.json), [D12 versus D6](../artifacts/audits/binary-d12-20261226/d12-vs-D6.json), [operating points and source slices](../artifacts/audits/binary-d12-20261226/options.json). D12 remains in `%LOCALAPPDATA%/RetinaBench/d12-ordinal-384-pilot-v1/latest.pt`. No locked-test inference occurred.

## Where to focus

1. **Verify source labels and image quality.** At D6's 0.5 threshold, 441/551 errors were grade 1 false positives or grade 2 false negatives. MMRDR and EyePACS have different error patterns. A blinded, source-stratified review with qualified graders can distinguish label disagreement from model errors. Keep adjudication separate from original labels.
2. **Try E1 source weighting.** Compare with the saved fine384 control using exactly the same D6 initialization, 2,049 training rows, seed, batch, optimizer and one-pass schedule. The only intended change is per-source binary BCE weighting. In the selected sample, EyePACS has 1,301 rows, MMRDR 571 and APTOS 177. The normalized weights are 0.7753, 1.1703 and 2.1020 respectively. The cap is applied before mean normalization. Earlier five-grade D6 used source-family weights, so this is a new binary comparison of a related idea. It may help APTOS while harming EyePACS or MMRDR. It has no measured benefit yet.
3. **Seek independent validation.** Use an authorized, independently graded cohort with patient IDs and deduplication. D6 has seen the current training sources, so a source already in D6 training cannot become a genuinely unseen source through a later split. Set thresholds before external evaluation.
4. **Consider domain alignment or a retinal-specific encoder only after the above.** These introduce additional complexity and need matched controls, license checks and source-independent evaluation. The [WACV domain-generalization study](https://openaccess.thecvf.com/content/WACV2025/papers/Chokuwa_Divergent_Domains_Convergent_Grading_Enhancing_Generalization_in_Diabetic_Retinopathy_Grading_WACV_2025_paper.pdf) motivates a possible later experiment. A [grader variability study](https://www.mdpi.com/2077-0383/11/11/3125) supports reviewing disagreements. Neither predicts results on this project.

## Thresholds and safety

The [operating-point report](../artifacts/audits/binary-d12-20261226/options.json) shows D6 on the 3,274-row check at 0.5 had 189 false negatives and 89 false positives. A 90%-sensitivity target chosen on calibration reduced false negatives to 94 and raised false positives to 254, with observed specificity 89.31%. This is a tradeoff, not an increase in ranking quality. Do not select a clinical threshold from these reused data.

The binary target is grade 0–1 versus 2–4. Grade 1 includes mild DR. The model cannot diagnose diabetes, rule out eye disease or establish clinical readiness. Unknown patient links, source overlap and repeated development selection limit confidence.

## E1 promotion

Use the [manual runbook](EXPERIMENT_E_RUNBOOK.md). Compare E1 against fine384 and D6 with separate calibration thresholds. The existing [promotion rules](BOUNDARY_D11_D12_DECISION.md) require matched-specificity grade 2 gain of at least 2 pp with a positive lower paired interval, nonnegative AUC delta with lower interval at least −0.005, specificity loss at most 1 pp, grade 1 FPR increase at most 2 pp and no increase in total errors. A pass permits research review only. Report each source, repeat with another seed and obtain independent validation before scaling.

## E1 and E2 completion · 2026-12-27
E1 tied fine384 on check errors and failed promotion. E2 pairwise ranking also failed promotion. Keep D6 provisional and prioritize blinded source-label review and independent validation. [E2 results](../artifacts/audits/binary-e2-20261227/rank-vs-control.json), [runbook](EXPERIMENT_E2_RUNBOOK.md).
