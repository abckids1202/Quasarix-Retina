# Binary release checklist

- [x] Record the binary target and preserve prior five-grade artifacts.
- [x] Verify reviewed manifest hashes and known group separation.
- [x] Complete D5 development baseline and record errors and limitations.
- [x] Verify GPU smoke test, checkpoint round trip and synthetic resume.
- [x] Run D6 and compare against D5 on development data. See [evaluation](EVALUATION_REPORT.md).
- [ ] Freeze model, threshold, preprocessing, quality policy and evaluation code.
- [ ] Establish defensible independent evaluation or explicitly mark it pending.
- [ ] Update the model card with the selected checkpoint and evaluation status.
- [ ] Verify image rights and attribution for every public example.
- [ ] Migrate and test the public UI contract with research-only language.
- [ ] Verify production build, privacy, accessibility and release rollback.

See the [readiness report](D6_TRAINING_READINESS.md) for evidence. No deployment or test-set evaluation is authorized by this checklist alone.
