# Ubuntu verification review

This is a local proposal based on the approved public release 8ef8667. No deployment, secrets, write token, private dataset, repository uploads or model artifacts are required. The job downloads the official model and uses only the CC0 radiograph. Scientific results and app code are unchanged.

## Execution boundary

Review branch codex/xray-linux-review does not match the push trigger. After separate approval, pushing its reviewed commit to codex/run-xray-linux-verification would start the Ubuntu job. Never push that execution ref just to share a review. Manual dispatch requires the workflow to exist on the default branch. The job has read-only contents access, disables persisted checkout credentials and has a 35-minute timeout. No deployment follows a successful run.

## Acceptance checks

- Ubuntu 24.04 x86-64, Python 3.11, isolated virtual environment and CPU-only wheels. The direct hashed PyTorch links avoid imposing a secondary index on unrelated packages. These Linux wheels require CPython 3.11. Use the same Python version on Community Cloud.
- Check dependency consistency before and after adding test tools. Keep the resolved application versions constrained. The installed package list appears in the log.
- Start without weights. Verify the expected SHA-256 before deserialisation. Measure imports, checkpoint retrieval, sample scoring and three nonconstant attribution maps in separate processes. Process peaks include imports. The suite independently checks the IG completeness residual and target selection.
- Run the public suite with at least 36 cases, zero skips and no failures. The private cohort is neither required nor retrieved.
- Launch a fresh loopback-only Streamlit process with a fresh plotting cache and already verified weights. Compare health readiness with two Chromium sessions reaching real explanations. Verify sample-only controls, isolation after reset, both disconnects, a live health check after the shortened session TTL and server termination. Report server RSS sampled every 100 ms, excluding browsers. Allocator retention is possible. This is a short smoke test, not a sustained leak or load test.
- Review the job summary and test log before approving any merge. A green Ubuntu run alone does not certify Community Cloud resource limits. Compare observed peaks, startup and outbound model access against the target environment.

## If the run succeeds

Use main only after the reviewed requirements change is accepted. Configure app.py, Python 3.11 and leave XRAY_LOCAL unset. Do not use run.sh on a public host because it enables local uploads. If the full model exceeds the available resources, retain the separate precomputed sample viewer. No hosting or publication step is included here.
