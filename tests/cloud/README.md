# tests/cloud: fake-gcloud tests for the cloud launchers

These tests run `cloud/af3_run.sh` and `cloud/v5e_bisect.sh` end to end against a fake
`gcloud`. The fake runs every SSH command for real in a local folder that stands in for
the VM, and injects failures on request. No test creates, reads or deletes anything in
Google Cloud.

```bash
bash tests/cloud/run_all.sh          # all twelve suites (135 scenarios)
bash tests/cloud/mkrepo.sh           # or one scenario at a time:
bash tests/cloud/run.sh probe_l4 ok PLATFORM=l4 FAKE_PLATFORM=l4 ZONES=us-east4-a
```

The tests need the frozen inputs of the 10 pilot targets in `data/inputs/` (Zenodo record R1) and the AlphaFold 3
environment `third_party/alphafold3/.venv`. Neither is in git. Without the inputs, every script stops with a message.

Everything is written under `$CLOUD_TEST_WORK` (default `${TMPDIR:-/tmp}/af3-cloud-tests`),
outside the repository. That folder holds the scratch copy of the code under test, plus
one `state_<scenario>/` folder per scenario: the launcher output in `out`, the fake VM's
home in `home/`, the fake bucket in `bucket/` and the fetched results in `fetched/`.

## Safety

The tests must never reach the real `gcloud`. On 2026-10-09 a fake that was not
executable let `PATH` fall through to the real one, and a test created a real VM, which
was deleted after about 3.5 minutes. So:

- `common.sh` (sourced by every script) and `ctrlc.py` refuse to run unless every file
  in `bin/` is executable and `gcloud` on the test `PATH` is `bin/gcloud`;
- every launcher run gets an empty `CLOUDSDK_CONFIG` folder, a nonexistent project, and
  no credential variables. A real `gcloud` reached by mistake therefore has no account
  ("You do not currently have an active account selected").

After adding or editing a file in `bin/`, `chmod +x` it.

A test must also never block a real launch. `cloud/af3_run_many.sh` refuses to start while another launcher
runs, and finds them by the name `cloud/af3_run.sh` in a process's command line (any checkout, relative or absolute
path). So the scratch repository holds the launcher only as `cloud/af3_run.testkit.sh` (`mkrepo.sh`), every test
runs it under that name (`run.sh`, `ctrlc.py`, `resume.py`, `tests/many/e2e_launcher.sh`), and `fake_env` sets
`AF3_TEST_LAUNCHER_NAME=af3_run.testkit.sh`, so a wrapper under test scans for test launchers and a real wrapper
never sees one (on 2026-10-27 a test process named `cloud/af3_run.sh` made a real wrapper refuse to start).
`tests/many` checks both sides.

## Files

| File | Purpose |
|---|---|
| `common.sh` | Paths (`KIT`, `REPO`, `WORK`), the guard, the fake environment |
| `run.sh` | One launcher run: `run.sh NAME SCENARIO [VAR=value ...]`, summary printed |
| `mkrepo.sh` | Scratch copy of the code under test in `$WORK/repo`, plus the v6e reference structures if present |
| `ctrlc.py` | Ctrl-C during setup or during the plan |
| `suite_1_basics.sh` | Every platform, OOM, SSH drop and loss, deadline, GCS weights, input mismatches, refusals, prompt, Ctrl-C |
| `suite_2_resilience.sh` | Preemption, results bucket, `FETCH` light/full, L4 Flex-start, prices by region, the V0 to V9 bisection |
| `suite_3_zones_gpu_plans.sh` | L4 zone fallback, `JAX_PLATFORMS` on the GPU path (fails on `gpu`/`rocm`), the v5e samples plan |
| `suite_4_tpu_stack.sh` | TPU stack: `LIBTPU_VERSION`, the exit-5 check, `tpu_runtime` records, the `stack_validation` plan (two libtpu versions on one VM, switch failure, comparison after the fetch) |
| `suite_5_pilot.sh` | The pilot launches as they will be run (`WEIGHTS=gcs`, results bucket, `FETCH=full`): `pilot.yaml` on v5e and v6e, one L4 and one CPU split plan, the weights URI never printed, the whole plan refused on l4 and cpu; cache check: every fresh process starts from an empty cache, every warm process loads the executable its source fresh run wrote (the fake `vm/run_alphafold.py` keys the cache like jax 0.10.2: per token bucket, plus the cache folder path unless `JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none`) |
| `suite_6_connection.sh`, `resume.py` | Connection loss and resume (after the 2026-10-09 network incident): network loss while the VM runs (no deletion, the follow resumes), past the deadline, with the VM deleted by Google meanwhile; `EXIT_CODE` and `final_status.json` in the bucket, read from there when SSH is lost; resume mode after the launcher is killed, with the session's launch record and without one, refusing a VM that is not the session's |
| `suite_7_memlimit.sh` | The memory-limit plans (`harness/plans/memlimit/`): one fresh process per input size, in increasing order, and the stop rule when a size runs out of memory or exceeds the time limit (the cause recorded, the later sizes not run, the launcher's exit code 0) |
| `suite_8_followups.sh` | Launches of follow-ups 1 and 2: inputs listed in a manifest of their own and checked against it on the laptop and on the VM, a changed input refused before any VM, `--save_embeddings=true` and the embedding files fetched with `FETCH=light` |
| `suite_9_followups34.sh` | Launches of follow-ups 3 and 4: `PLATFORM=a100` (a2-ultragpu-1g, on demand) with zone fallback, a card that reports 40 GB refused by the device check, other machine types and zones refused before any VM, a `cpu60` part on Spot |
| `suite_10_feat.sh` | Follow-up 5 (featurisation only): the plan's host on the create call, `WEIGHTS=none` with a weights URI in the shell (never uploaded), the CCD upload and its check on the VM; refusals (host mismatch, weights, CCD missing or different, PLATFORM=l4, `WEIGHTS=none` on a model plan) |
| `suite_11_msa.sh` | Follow-up 6 launcher support: the plan dates printed, a launch after `launch_by` refused before any VM, a `rep_start: 2` plan running r2 only |
| `suite_12_fu7_10.sh` | Follow-ups 7 to 9 launcher support: `PLATFORM=h100` (a3-highgpu-1g, Spot, an H100 80 GB in `setup.json`), a plan's `stack` installed and checked on L4 and v6e and kept in the launch record, a seeds plan past the frozen input's seeds (`seeds_beyond_input`); refusals (`STACK` in the shell, a `LIBTPU_VERSION` that disagrees with the stack, another machine type or zone on h100); the Eigen archive (`eigen_source: archive`: installed from the fake bucket by the real `cloud/vm_eigen_source.sh` and recorded, other bytes refused, `EIGEN_SOURCE` in the shell refused, a plan without the key unchanged) |
| `run_all.sh`, `summarize.py` | All suites; a scenario fails the check if its exit code is not the expected one, a VM is left, or a GPU path sets `gpu`/`rocm` |
| `bin/gcloud` | The fake: create, describe (also labels), ssh, scp, delete, operations, `storage rsync`, `cp` and `cat`, a laptop-side network outage (`FAKE_NET_DOWN`); scenarios and zone behaviours listed in its header |
| `bin/fake_rsync.py`, `bin/uv`, `bin/nvidia-smi`, `bin/setsid` | Fake bucket copy, venv installs (records the libtpu and jaxlib versions per venv), GPU listing, `setsid` for macOS |
| `vm/` | Test doubles on the fake VM: setup (it runs the real `cloud/vm_tpu_stack.sh` and `cloud/vm_device_check.sh`), the venv `python` (it records `JAX_PLATFORMS`, fails like JAX 0.10.2 on `gpu`/`rocm`, and writes libtpu logs with the real build labels), `run_alphafold.py` (on v5e, more than one sample segfaults only with libtpu 0.0.42.1, as measured) |
| `fixtures/` | Real insert-operation errors from 2026-10-08/09 (project and IDs redacted): us-east4-c suggesting us-east4-a, us-central1-b without a suggestion, a Flex-start stockout after a 32-minute queue |

`FAKE_REAL_PY` is the local AlphaFold3 venv's python (`third_party/alphafold3/.venv`). It
runs the test doubles and the real JAX device check for `PLATFORM=cpu`. The samples-plan
test compares structures only if `results/af3/20261008T165218Z_v6e_probe/` exists locally.
