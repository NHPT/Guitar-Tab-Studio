# Slakh-only MT3 candidate completion v1 fast-r3 runtime amendment

Status: frozen operational amendment after the incomplete fast-r2 quality run.

The fast-r2 quality run completed 40 of 268 records and then terminated after
a CUDA illegal-memory-access error. The process produced no aggregate quality
report. Its result ZIP is failure evidence only and must not be interpreted as
a completed audit.

Fast-r3 changes orchestration and recovery only:

- the formal quality audit is launched by a Python controller from the bundle
  working directory;
- all command-line input and output paths are relative to that directory;
- an atomic aggregate-only checkpoint is committed after each completed or
  non-CUDA-failed record;
- no track identifier, audio path, filename, or per-track metric is written to
  the checkpoint;
- CUDA workers are proactively replaced after a bounded number of records;
- a CUDA context error terminates that worker without another CUDA API call;
- the controller starts a fresh worker and resumes at the uncommitted record;
- the controller waits between workers while free GPU memory is below the
  configured floor or GPU utilization is above the configured ceiling;
- every new controller session fully verifies frozen input hashes once, while
  workers within that session reuse a metadata-bound verification cache.

The model checkpoint, input partition, candidate caches, matching rules,
quality labels, metric definitions, segment batch size, maximum decode length,
FP16 autocast, TF32 setting, and decoder KV-cache algorithm are unchanged from
fast-r2. The passed fast-r2 resource pilot therefore remains the authorization
for this operationally equivalent quality run.

Because fast-r2 had no progress checkpoint, the first fast-r3 run starts from
record zero. Any later interruption resumes from the latest atomic checkpoint.
