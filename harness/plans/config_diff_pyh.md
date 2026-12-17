# Follow-up 29: the Python patch release with xla attention on the H100 and the A100, settings of each arm against its recorded sessions (harness/plans/config_diff_fu29_33.py --label pyh)

Source: as recorded in the sessions, with the image each session's wrapper log printed (GPUs), the Eigen source of its build and its Python install (job.log, python_install.json). New: as the plans, harness/configs.yaml, harness/run_af3.py and cloud/af3_run.sh resolve them, with the provisioning of item f (h100 spot, a100 spot), the A100 machine type a2-ultragpu-1g, the image af2-tpu-benchmark/af3-accel-2204-nvidia-580 on the GPUs (set at launch) and the plan key python_install. Allowed differences: image (as the wrapper log printed it for each session), label, provisioning, python_install plan key (python_install.json), repetitions of the arm (r = fresh, w = warm rerun), uv release and CPython (job.log; the plan key where it is set). Every other row must be the same.

## Hdp against Hd (5 recorded sessions, 5 plans)

| setting | recorded | planned | |
|---|---|---|---|
| platform | `h100` | `h100` | same |
| provisioning | `spot` | `spot` | same |
| weights | `gcs` | `gcs` | same |
| machine type | `a3-highgpu-1g` | `a3-highgpu-1g` | same |
| label | `f32` | `pyh` | intended |
| config name | `h100_xla_det` | `h100_xla_det` | same |
| config description | `NVIDIA H100 80 GB, XLA attention, --xla_gpu_deterministic_ops=true (follow-up 14, Hd)` | `NVIDIA H100 80 GB, XLA attention, --xla_gpu_deterministic_ops=true (follow-up 14, Hd)` | same |
| config (harness/configs.yaml entry, without its description) | `{"env": {"JAX_PLATFORMS": "cuda", "XLA_CLIENT_MEM_FRACTION": "0.95", "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false --xla_gpu_deterministic_ops=true", "XLA_PYTHON_CLIENT_PREALLOCATE": "true"}, "flash_attention_implementation": "xla", "jax_backend": "gpu"}` | `{"env": {"JAX_PLATFORMS": "cuda", "XLA_CLIENT_MEM_FRACTION": "0.95", "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false --xla_gpu_deterministic_ops=true", "XLA_PYTHON_CLIENT_PREALLOCATE": "true"}, "flash_attention_implementation": "xla", "jax_backend": "gpu"}` | same |
| environment (xla_env) | `{"JAX_LOG_COMPILES": "1", "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": "none", "JAX_PLATFORMS": "cuda", "XLA_CLIENT_MEM_FRACTION": "0.95", "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false --xla_gpu_deterministic_ops=true", "XLA_PYTHON_CLIENT_PREALLOCATE": "true"}` | `{"JAX_LOG_COMPILES": "1", "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": "none", "JAX_PLATFORMS": "cuda", "XLA_CLIENT_MEM_FRACTION": "0.95", "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false --xla_gpu_deterministic_ops=true", "XLA_PYTHON_CLIENT_PREALLOCATE": "true"}` | same |
| software stack (jax, jaxlib, libtpu or jax-cuda12 plugin and pjrt) | `{"jax": "0.10.2", "jax-cuda12-pjrt": "0.10.2", "jax-cuda12-plugin": "0.10.2", "jaxlib": "0.10.2"}` | `{"jax": "0.10.2", "jax-cuda12-pjrt": "0.10.2", "jax-cuda12-plugin": "0.10.2", "jaxlib": "0.10.2"}` | same |
| AlphaFold3 commit | `85c4d20505fd5cef05eac22b534d4e793971ae69` | `85c4d20505fd5cef05eac22b534d4e793971ae69` | same |
| af3_tpu.patch SHA-256 | `e4bb8c326137ebb4903aad98d72592e8b6858c82dc6f4c1517848119e0520a4b` | `e4bb8c326137ebb4903aad98d72592e8b6858c82dc6f4c1517848119e0520a4b` | same |
| run_alphafold.py SHA-256 | `c62bfaca9476c57c519429abc7f57d8db05165487165cbb463308e98b5f7ace4` | `c62bfaca9476c57c519429abc7f57d8db05165487165cbb463308e98b5f7ace4` | same |
| buckets | `null` | `null` | same |
| save_embeddings | `false` | `false` | same |
| recycles, diffusion samples | `[null, null]` | `[null, null]` | same |
| per-process timeout (min), entry, log_compiles, order | `[180.0, true, true, "tokens"]` | `[180.0, true, true, "tokens"]` | same |
| input manifest | `inputs/manifest.csv` | `inputs/manifest.csv` | same |
| seeds per process | `1` | `1` | same |
| run_alphafold command | `cd third_party/alphafold3 && JAX_PLATFORMS=cuda XLA_FLAGS=--xla_gpu_enable_triton_gemm=false --xla_gpu_deterministic_ops=true XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_CLIENT_MEM_FRACTION=0.95 JAX_LOG_COMPILES=1 JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none AF3_ENTRY_STATS=<target>/af3_entry_stats.json .venv/bin/python ../../harness/af3_entry.py --json_path=<target>/work/input_seeds.json --output_dir=<target>/af3_output '--model_dir=<model_dir>' --jax_backend=gpu --flash_attention_implementation=xla --run_data_pipeline=false --jax_compilation_cache_dir=<cache>` | `cd third_party/alphafold3 && JAX_PLATFORMS=cuda XLA_FLAGS=--xla_gpu_enable_triton_gemm=false --xla_gpu_deterministic_ops=true XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_CLIENT_MEM_FRACTION=0.95 JAX_LOG_COMPILES=1 JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none AF3_ENTRY_STATS=<target>/af3_entry_stats.json .venv/bin/python ../../harness/af3_entry.py --json_path=<target>/work/input_seeds.json --output_dir=<target>/af3_output '--model_dir=<model_dir>' --jax_backend=gpu --flash_attention_implementation=xla --run_data_pipeline=false --jax_compilation_cache_dir=<cache>` | same |
| repetitions of the arm (r = fresh, w = warm rerun) | `r1, r2` | `r1` | intended |
| seeds of the arm | `1 to 5` | `1 to 5` | same |
| image (as the wrapper log printed it for each session) | `af2-tpu-benchmark/af3-accel-2204-nvidia-580 (5 sessions)` | `af2-tpu-benchmark/af3-accel-2204-nvidia-580 (set at launch)` | intended |
| Eigen source of the AlphaFold3 build | `archive 3.4.0 commit 3147391d946bb4b6c68edd901f2add6ac1f31f8c` | `archive 3.4.0 commit 3147391d946bb4b6c68edd901f2add6ac1f31f8c` | same |
| uv release and CPython (job.log; the plan key where it is set) | `uv 0.13.8, CPython 3.12.16` | `uv 0.13.8, CPython 3.12.15` | intended |
| python_install plan key (python_install.json) | `none` | `uv 0.13.8, CPython 3.12.15, build requirements before 2026-11-13T12:00:00Z` | intended |
| entry, log_compiles, order (without the per-process timeout) | `[true, true, "tokens"]` | `[true, true, "tokens"]` | same |

## Adp against Ad (5 recorded sessions, 5 plans)

| setting | recorded | planned | |
|---|---|---|---|
| platform | `a100` | `a100` | same |
| provisioning | `spot` | `spot` | same |
| weights | `gcs` | `gcs` | same |
| machine type | `a2-ultragpu-1g` | `a2-ultragpu-1g` | same |
| label | `f32` | `pyh` | intended |
| config name | `a100_xla_det` | `a100_xla_det` | same |
| config description | `NVIDIA A100 80 GB, XLA attention, --xla_gpu_deterministic_ops=true (follow-up 14, Ad)` | `NVIDIA A100 80 GB, XLA attention, --xla_gpu_deterministic_ops=true (follow-up 14, Ad)` | same |
| config (harness/configs.yaml entry, without its description) | `{"env": {"JAX_PLATFORMS": "cuda", "XLA_CLIENT_MEM_FRACTION": "0.95", "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false --xla_gpu_deterministic_ops=true", "XLA_PYTHON_CLIENT_PREALLOCATE": "true"}, "flash_attention_implementation": "xla", "jax_backend": "gpu"}` | `{"env": {"JAX_PLATFORMS": "cuda", "XLA_CLIENT_MEM_FRACTION": "0.95", "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false --xla_gpu_deterministic_ops=true", "XLA_PYTHON_CLIENT_PREALLOCATE": "true"}, "flash_attention_implementation": "xla", "jax_backend": "gpu"}` | same |
| environment (xla_env) | `{"JAX_LOG_COMPILES": "1", "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": "none", "JAX_PLATFORMS": "cuda", "XLA_CLIENT_MEM_FRACTION": "0.95", "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false --xla_gpu_deterministic_ops=true", "XLA_PYTHON_CLIENT_PREALLOCATE": "true"}` | `{"JAX_LOG_COMPILES": "1", "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": "none", "JAX_PLATFORMS": "cuda", "XLA_CLIENT_MEM_FRACTION": "0.95", "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false --xla_gpu_deterministic_ops=true", "XLA_PYTHON_CLIENT_PREALLOCATE": "true"}` | same |
| software stack (jax, jaxlib, libtpu or jax-cuda12 plugin and pjrt) | `{"jax": "0.10.2", "jax-cuda12-pjrt": "0.10.2", "jax-cuda12-plugin": "0.10.2", "jaxlib": "0.10.2"}` | `{"jax": "0.10.2", "jax-cuda12-pjrt": "0.10.2", "jax-cuda12-plugin": "0.10.2", "jaxlib": "0.10.2"}` | same |
| AlphaFold3 commit | `85c4d20505fd5cef05eac22b534d4e793971ae69` | `85c4d20505fd5cef05eac22b534d4e793971ae69` | same |
| af3_tpu.patch SHA-256 | `e4bb8c326137ebb4903aad98d72592e8b6858c82dc6f4c1517848119e0520a4b` | `e4bb8c326137ebb4903aad98d72592e8b6858c82dc6f4c1517848119e0520a4b` | same |
| run_alphafold.py SHA-256 | `c62bfaca9476c57c519429abc7f57d8db05165487165cbb463308e98b5f7ace4` | `c62bfaca9476c57c519429abc7f57d8db05165487165cbb463308e98b5f7ace4` | same |
| buckets | `null` | `null` | same |
| save_embeddings | `false` | `false` | same |
| recycles, diffusion samples | `[null, null]` | `[null, null]` | same |
| per-process timeout (min), entry, log_compiles, order | `[180.0, true, true, "tokens"]` | `[180.0, true, true, "tokens"]` | same |
| input manifest | `inputs/manifest.csv` | `inputs/manifest.csv` | same |
| seeds per process | `1` | `1` | same |
| run_alphafold command | `cd third_party/alphafold3 && JAX_PLATFORMS=cuda XLA_FLAGS=--xla_gpu_enable_triton_gemm=false --xla_gpu_deterministic_ops=true XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_CLIENT_MEM_FRACTION=0.95 JAX_LOG_COMPILES=1 JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none AF3_ENTRY_STATS=<target>/af3_entry_stats.json .venv/bin/python ../../harness/af3_entry.py --json_path=<target>/work/input_seeds.json --output_dir=<target>/af3_output '--model_dir=<model_dir>' --jax_backend=gpu --flash_attention_implementation=xla --run_data_pipeline=false --jax_compilation_cache_dir=<cache>` | `cd third_party/alphafold3 && JAX_PLATFORMS=cuda XLA_FLAGS=--xla_gpu_enable_triton_gemm=false --xla_gpu_deterministic_ops=true XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_CLIENT_MEM_FRACTION=0.95 JAX_LOG_COMPILES=1 JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none AF3_ENTRY_STATS=<target>/af3_entry_stats.json .venv/bin/python ../../harness/af3_entry.py --json_path=<target>/work/input_seeds.json --output_dir=<target>/af3_output '--model_dir=<model_dir>' --jax_backend=gpu --flash_attention_implementation=xla --run_data_pipeline=false --jax_compilation_cache_dir=<cache>` | same |
| repetitions of the arm (r = fresh, w = warm rerun) | `r1, r2` | `r1` | intended |
| seeds of the arm | `1 to 5` | `1 to 5` | same |
| image (as the wrapper log printed it for each session) | `af2-tpu-benchmark/af3-accel-2204-nvidia-580 (5 sessions)` | `af2-tpu-benchmark/af3-accel-2204-nvidia-580 (set at launch)` | intended |
| Eigen source of the AlphaFold3 build | `archive 3.4.0 commit 3147391d946bb4b6c68edd901f2add6ac1f31f8c` | `archive 3.4.0 commit 3147391d946bb4b6c68edd901f2add6ac1f31f8c` | same |
| uv release and CPython (job.log; the plan key where it is set) | `uv 0.13.8, CPython 3.12.16` | `uv 0.13.8, CPython 3.12.15` | intended |
| python_install plan key (python_install.json) | `none` | `uv 0.13.8, CPython 3.12.15, build requirements before 2026-11-13T12:00:00Z` | intended |
| entry, log_compiles, order (without the per-process timeout) | `[true, true, "tokens"]` | `[true, true, "tokens"]` | same |

Settings that differ beyond the allowed ones: 0
