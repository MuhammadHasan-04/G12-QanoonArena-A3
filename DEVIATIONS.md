# DEVIATIONS.md — Group G12

List every change from the fixed rules in `harness/config.yaml` or the harness code.
If you made no changes, write "None" below and submit this file anyway.
Unreported changes remove your results from the paper and cost the Step 5 marks.

`harness/` and `harness/config.yaml` are unchanged. All our work is in `agent/`
(memory, citation checker, dashboard and error-label helpers) and `notebooks/`.
All submitted results use `--backend hf` with the pinned model and the three fixed seeds.

| Date | What we changed | Why | Which results it affects |
| --- | --- | --- | --- |
| 2026-12-01 | Pinned `transformers==4.57.1`, `trl==0.24.0`, `peft==0.17.1`, `accelerate==1.10.1` (instead of the Kaggle-image default `transformers` 5.x) | `transformers` 5.x changes what `generate()` returns for a chat template and breaks `harness.evaluate`; this is allowed by `requirements.txt` (`transformers>=4.51`) | None — same prompts, same model, same decoding; only the library version that runs them |
| 2026-12-01 | The memory-ablation experiment (`G12K3`, `QA_M2_TOPK=3`, M2+A0 on the practice set) ran with 2 of the planned 3 seeds (13, 42), not 3 | Weekly Kaggle GPU quota ran out before the third seed (2026) could run | Only the ablation table in `report/section.tex`; the four required versions (M0+A0, M2+A0, M0+A1, M2+A1) each have all 3 seeds on both the secret test and the practice set |
