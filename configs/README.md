# Sanitized configuration excerpts

These YAML files are the training configurations used for the reported
models. Dataset paths have been replaced with `/path/to/MedicalData`.

| File | Model | Key settings |
|---|---|---|
| `cplir_all_in_one.yml` | All-in-one | `dim=48`, blocks `[4,6,6,8]`, ML kernel with routed beta, 400k iters |
| `cplir_ts_ct.yml` | Task-specific CT | same backbone, single-modality beta table, 200k iters |
