# Reproduce from separately acquired inputs

Use Python 3.11 and the README setup. On Apple Silicon install requirements-lock.txt in place of requirements-dev.txt to match the measured environment. In a fresh, private working copy, review THIRD_PARTY_NOTICES.md before running. The script retrieves the pinned test shard into data/external and validates its digest. Model retrieval verifies the checkpoint separately. Neither download is part of the public archive.

~~~sh
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
set -e
for stage in prepare_dataset device run_inference evaluate_xai summarize convergence generate_figures audit recheck validation
do
  python -m experiments.$stage
done
python -m experiments.stress ig
python -m experiments.stress random
python -m experiments.stress neutral
python -m experiments.mechanism
python -m experiments.sensitivity
python -m experiments.report
python -m pytest -q
~~~

Keep the private output under access control. The study uses seed 412 for sampling and original resampling. Additional orders use NumPy SeedSequence inputs [8000 + replicate, zero-based pair index] with ten replicates. Sensitivity intervals resample entire pairs using seed 739. The integrity checks depend on original per-image files and maps. The public tests can run without the NIH shard and validate curve integrals using cohort means. Timing and small floating-point differences depend on hardware.

The report combines the recorded study narrative with computed tables. Review any new results before reusing that text. For a fresh run use an empty private cache. Do not mix code revisions or replace the dataset under a cached run. Do not publish the resulting private checkout.
