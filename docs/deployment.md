# Staging checklist

Use app.py, Python 3.11 and requirements.txt on Linux x86-64. The macOS lock is for local reproduction. See [Community Cloud dependency management](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies). Keep XRAY_LOCAL unset. Confirm only the public sample is offered and outbound access to the official checkpoint is permitted. Provision writable ephemeral model storage. Never attach the private study cache.

The Linux wheel resolution check covers package availability only. Verify cold starts, peak memory during simultaneous IG runs, download integrity, screenshots, all pages and exports in a controlled staging instance before release. Keep the model credits visible and verify that study ZIP exports contain aggregate tables only. No cloud instance has been provisioned.
