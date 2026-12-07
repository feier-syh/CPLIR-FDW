# Sanitized configuration excerpts

These YAML files are the training configurations used for the reported
models. Dataset paths have been replaced with `/path/to/MedicalData`; no
data, checkpoints, or logs are included.

| File | Model | Key settings |
|---|---|---|
| `cplir_v15_all_in_one.yml` | v15 all-in-one | `dim=48`, blocks `[4,6,6,8]`, ML kernel with routed beta, 400k iters |
| `cplir_v15_ts_ct.yml` | v15 task-specific CT | same backbone, single-modality beta table, 200k iters |
| `cplir_v17_canonical.yml` | v17 canonical | fixed `alpha=0.7`, `beta=1.0`, 400k iters |
