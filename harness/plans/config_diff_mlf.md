# Follow-up 33: memory limit per chip with the float32 trunk, settings of each arm against its recorded sessions (harness/plans/config_diff_fu29_33.py --label mlf)

Source: as recorded in the sessions, with the image each session's wrapper log printed (GPUs), the Eigen source of its build and its Python install (job.log, python_install.json). New: as the plans, harness/configs.yaml, harness/run_af3.py and cloud/af3_run.sh resolve them, with the provisioning of item f (v5e standard, v6e flex_start, l4 standard, a100 spot, h100 spot), the A100 machine type a2-ultragpu-1g, the image af2-tpu-benchmark/af3-accel-2204-nvidia-580 on the GPUs (set at launch) and the plan key python_install. Allowed differences: buckets, image (as the wrapper log printed it for each session), label, per-process timeout (min), entry, log_compiles, order, provisioning, repetitions of the arm (r = fresh, w = warm rerun), seeds of the arm, uv release and CPython (job.log; the plan key where it is set). Every other row must be the same.

## V5f against V5f (8 recorded sessions, 3 plans)

| setting | recorded | planned | |
|---|---|---|---|
| platform | `v5e` | `v5e` | same |
| provisioning | `standard` | `standard` | same |
| weights | `gcs` | `gcs` | same |
| machine type | `v5litepod-1` | `v5litepod-1` | same |
| image | `TPU runtime v2-alpha-tpuv5-lite` | `TPU runtime v2-alpha-tpuv5-lite` | same |
| libtpu | `0.0.43.2` | `0.0.43.2` | same |
| label | `f32` | `mlf` | intended |
| config name | `tpu_xla_fu13_f32` | `tpu_xla_fu13_f32` | same |
| config description | `Cloud TPU, XLA attention, af3_tpu.patch, float32 trunk (bfloat16 none, matmuls highest; follow-up 13, V6f)` | `Cloud TPU, XLA attention, af3_tpu.patch, float32 trunk (bfloat16 none, matmuls highest; follow-up 13, V6f)` | same |
| config (harness/configs.yaml entry, without its description) | `{"env": {"AF3_FU13_BFLOAT16": "none", "JAX_DEFAULT_MATMUL_PRECISION": "highest"}, "flash_attention_implementation": "xla", "jax_backend": "tpu"}` | `{"env": {"AF3_FU13_BFLOAT16": "none", "JAX_DEFAULT_MATMUL_PRECISION": "highest"}, "flash_attention_implementation": "xla", "jax_backend": "tpu"}` | same |
| environment (xla_env) | `{"JAX_DEFAULT_MATMUL_PRECISION": "highest", "JAX_LOG_COMPILES": "1", "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": "none"}` | `{"JAX_DEFAULT_MATMUL_PRECISION": "highest", "JAX_LOG_COMPILES": "1", "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": "none"}` | same |
| software stack (jax, jaxlib, libtpu or jax-cuda12 plugin and pjrt) | `{"jax": "0.10.2", "jaxlib": "0.10.2", "libtpu": "0.0.43.2"}` | `{"jax": "0.10.2", "jaxlib": "0.10.2", "libtpu": "0.0.43.2"}` | same |
| AlphaFold3 commit | `85c4d20505fd5cef05eac22b534d4e793971ae69` | `85c4d20505fd5cef05eac22b534d4e793971ae69` | same |
| af3_tpu.patch SHA-256 | `e4bb8c326137ebb4903aad98d72592e8b6858c82dc6f4c1517848119e0520a4b` | `e4bb8c326137ebb4903aad98d72592e8b6858c82dc6f4c1517848119e0520a4b` | same |
| run_alphafold.py SHA-256 | `c62bfaca9476c57c519429abc7f57d8db05165487165cbb463308e98b5f7ace4` | `c62bfaca9476c57c519429abc7f57d8db05165487165cbb463308e98b5f7ace4` | same |
| buckets | `null` | `[1280]`<br>`[1536]`<br>`[2048]` | intended |
| save_embeddings | `false` | `false` | same |
| recycles, diffusion samples | `[null, null]` | `[null, null]` | same |
| per-process timeout (min), entry, log_compiles, order | `[180.0, true, true, "tokens"]` | `[240.0, true, true, "tokens"]` | intended |
| input manifest | `inputs/manifest.csv` | `inputs/manifest.csv` | same |
| seeds per process | `1` | `1` | same |
| libtpu build | `libtpu_lts_20260630_b_RC06` | `libtpu_lts_20260630_b_RC06` | same |
| run_alphafold command | `cd third_party/alphafold3 && JAX_DEFAULT_MATMUL_PRECISION=highest AF3_FU13_BFLOAT16=none JAX_LOG_COMPILES=1 JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none AF3_ENTRY_STATS=<target>/af3_entry_stats.json .venv/bin/python ../../harness/af3_entry.py --json_path=<target>/work/input_seeds.json --output_dir=<target>/af3_output '--model_dir=<model_dir>' --jax_backend=tpu --flash_attention_implementation=xla --run_data_pipeline=false --jax_compilation_cache_dir=<cache>` | `cd third_party/alphafold3 && JAX_DEFAULT_MATMUL_PRECISION=highest AF3_FU13_BFLOAT16=none JAX_LOG_COMPILES=1 JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none AF3_ENTRY_STATS=<target>/af3_entry_stats.json .venv/bin/python ../../harness/af3_entry.py --json_path=<target>/work/input_seeds.json --output_dir=<target>/af3_output '--model_dir=<model_dir>' --jax_backend=tpu --flash_attention_implementation=xla --run_data_pipeline=false --jax_compilation_cache_dir=<cache>` | same |
| repetitions of the arm (r = fresh, w = warm rerun) | `r1` | `r1` | same |
| seeds of the arm | `1 to 5` | `1 to 1` | intended |
| Eigen source of the AlphaFold3 build | `archive 3.4.0 commit 3147391d946bb4b6c68edd901f2add6ac1f31f8c` | `archive 3.4.0 commit 3147391d946bb4b6c68edd901f2add6ac1f31f8c` | same |
| uv release and CPython (job.log; the plan key where it is set) | `uv 0.13.8, CPython 3.12.16` | `the newest uv release and CPython 3.12 of the day (no python_install key)` | intended |
| python_install plan key (python_install.json) | `none` | `none` | same |
| entry, log_compiles, order (without the per-process timeout) | `[true, true, "tokens"]` | `[true, true, "tokens"]` | same |

## V6f against V6f (9 recorded sessions, 4 plans)

| setting | recorded | planned | |
|---|---|---|---|
| platform | `v6e` | `v6e` | same |
| provisioning | `flex_start` | `flex_start` | same |
| weights | `gcs` | `gcs` | same |
| machine type | `ct6e-standard-1t` | `ct6e-standard-1t` | same |
| image | `ubuntu-os-accelerator-images/ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e` | `ubuntu-os-accelerator-images/ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e` | same |
| libtpu | `0.0.43.2` | `0.0.43.2` | same |
| label | `why` | `mlf` | intended |
| config name | `tpu_xla_fu13_f32` | `tpu_xla_fu13_f32` | same |
| config description | `Cloud TPU, XLA attention, af3_tpu.patch, float32 trunk (bfloat16 none, matmuls highest; follow-up 13, V6f)` | `Cloud TPU, XLA attention, af3_tpu.patch, float32 trunk (bfloat16 none, matmuls highest; follow-up 13, V6f)` | same |
| config (harness/configs.yaml entry, without its description) | `{"env": {"AF3_FU13_BFLOAT16": "none", "JAX_DEFAULT_MATMUL_PRECISION": "highest"}, "flash_attention_implementation": "xla", "jax_backend": "tpu"}` | `{"env": {"AF3_FU13_BFLOAT16": "none", "JAX_DEFAULT_MATMUL_PRECISION": "highest"}, "flash_attention_implementation": "xla", "jax_backend": "tpu"}` | same |
| environment (xla_env) | `{"JAX_DEFAULT_MATMUL_PRECISION": "highest", "JAX_LOG_COMPILES": "1", "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": "none"}` | `{"JAX_DEFAULT_MATMUL_PRECISION": "highest", "JAX_LOG_COMPILES": "1", "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": "none"}` | same |
| software stack (jax, jaxlib, libtpu or jax-cuda12 plugin and pjrt) | `{"jax": "0.10.2", "jaxlib": "0.10.2", "libtpu": "0.0.43.2"}` | `{"jax": "0.10.2", "jaxlib": "0.10.2", "libtpu": "0.0.43.2"}` | same |
| AlphaFold3 commit | `85c4d20505fd5cef05eac22b534d4e793971ae69` | `85c4d20505fd5cef05eac22b534d4e793971ae69` | same |
| af3_tpu.patch SHA-256 | `e4bb8c326137ebb4903aad98d72592e8b6858c82dc6f4c1517848119e0520a4b` | `e4bb8c326137ebb4903aad98d72592e8b6858c82dc6f4c1517848119e0520a4b` | same |
| run_alphafold.py SHA-256 | `c62bfaca9476c57c519429abc7f57d8db05165487165cbb463308e98b5f7ace4` | `c62bfaca9476c57c519429abc7f57d8db05165487165cbb463308e98b5f7ace4` | same |
| buckets | `null` | `[1280]`<br>`[1536]`<br>`[2048]`<br>`[2560]` | intended |
| save_embeddings | `false` | `false` | same |
| recycles, diffusion samples | `[null, null]` | `[null, null]` | same |
| per-process timeout (min), entry, log_compiles, order | `[180.0, true, true, "tokens"]` | `[240.0, true, true, "tokens"]` | intended |
| input manifest | `inputs/manifest.csv` | `inputs/manifest.csv` | same |
| seeds per process | `1` | `1` | same |
| libtpu build | `libtpu_lts_20260630_b_RC06` | `libtpu_lts_20260630_b_RC06` | same |
| run_alphafold command | `cd third_party/alphafold3 && JAX_DEFAULT_MATMUL_PRECISION=highest AF3_FU13_BFLOAT16=none JAX_LOG_COMPILES=1 JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none AF3_ENTRY_STATS=<target>/af3_entry_stats.json .venv/bin/python ../../harness/af3_entry.py --json_path=<target>/work/input_seeds.json --output_dir=<target>/af3_output '--model_dir=<model_dir>' --jax_backend=tpu --flash_attention_implementation=xla --run_data_pipeline=false --jax_compilation_cache_dir=<cache>` | `cd third_party/alphafold3 && JAX_DEFAULT_MATMUL_PRECISION=highest AF3_FU13_BFLOAT16=none JAX_LOG_COMPILES=1 JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none AF3_ENTRY_STATS=<target>/af3_entry_stats.json .venv/bin/python ../../harness/af3_entry.py --json_path=<target>/work/input_seeds.json --output_dir=<target>/af3_output '--model_dir=<model_dir>' --jax_backend=tpu --flash_attention_implementation=xla --run_data_pipeline=false --jax_compilation_cache_dir=<cache>` | same |
| repetitions of the arm (r = fresh, w = warm rerun) | `r1, r2` | `r1` | intended |
| seeds of the arm | `1 to 5` | `1 to 1` | intended |
| Eigen source of the AlphaFold3 build | `archive 3.4.0 commit 3147391d946bb4b6c68edd901f2add6ac1f31f8c` | `archive 3.4.0 commit 3147391d946bb4b6c68edd901f2add6ac1f31f8c` | same |
| uv release and CPython (job.log; the plan key where it is set) | `uv 0.13.7, CPython 3.12.16` | `the newest uv release and CPython 3.12 of the day (no python_install key)` | intended |
| python_install plan key (python_install.json) | `none` | `none` | same |
| entry, log_compiles, order (without the per-process timeout) | `[true, true, "tokens"]` | `[true, true, "tokens"]` | same |

## Gf against Gf (60 recorded sessions, 5 plans)

| setting | recorded | planned | |
|---|---|---|---|
| platform | `l4` | `l4` | same |
| provisioning | `standard` | `standard` | same |
| weights | `gcs` | `gcs` | same |
| machine type | `g2-standard-8` | `g2-standard-8` | same |
| label | `why` | `mlf` | intended |
| config name | `l4_xla_fu13_f32` | `l4_xla_fu13_f32` | same |
| config description | `NVIDIA L4, XLA attention, float32 trunk (bfloat16 none, matmuls highest; follow-up 13, Gf)` | `NVIDIA L4, XLA attention, float32 trunk (bfloat16 none, matmuls highest; follow-up 13, Gf)` | same |
| config (harness/configs.yaml entry, without its description) | `{"env": {"AF3_FU13_BFLOAT16": "none", "JAX_DEFAULT_MATMUL_PRECISION": "highest", "JAX_PLATFORMS": "cuda", "XLA_CLIENT_MEM_FRACTION": "0.95", "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false", "XLA_PYTHON_CLIENT_PREALLOCATE": "true"}, "flash_attention_implementation": "xla", "jax_backend": "gpu"}` | `{"env": {"AF3_FU13_BFLOAT16": "none", "JAX_DEFAULT_MATMUL_PRECISION": "highest", "JAX_PLATFORMS": "cuda", "XLA_CLIENT_MEM_FRACTION": "0.95", "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false", "XLA_PYTHON_CLIENT_PREALLOCATE": "true"}, "flash_attention_implementation": "xla", "jax_backend": "gpu"}` | same |
| environment (xla_env) | `{"JAX_DEFAULT_MATMUL_PRECISION": "highest", "JAX_LOG_COMPILES": "1", "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": "none", "JAX_PLATFORMS": "cuda", "XLA_CLIENT_MEM_FRACTION": "0.95", "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false", "XLA_PYTHON_CLIENT_PREALLOCATE": "true"}` | `{"JAX_DEFAULT_MATMUL_PRECISION": "highest", "JAX_LOG_COMPILES": "1", "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": "none", "JAX_PLATFORMS": "cuda", "XLA_CLIENT_MEM_FRACTION": "0.95", "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false", "XLA_PYTHON_CLIENT_PREALLOCATE": "true"}` | same |
| software stack (jax, jaxlib, libtpu or jax-cuda12 plugin and pjrt) | `{"jax": "0.10.2", "jax-cuda12-pjrt": "0.10.2", "jax-cuda12-plugin": "0.10.2", "jaxlib": "0.10.2"}` | `{"jax": "0.10.2", "jax-cuda12-pjrt": "0.10.2", "jax-cuda12-plugin": "0.10.2", "jaxlib": "0.10.2"}` | same |
| AlphaFold3 commit | `85c4d20505fd5cef05eac22b534d4e793971ae69` | `85c4d20505fd5cef05eac22b534d4e793971ae69` | same |
| af3_tpu.patch SHA-256 | `e4bb8c326137ebb4903aad98d72592e8b6858c82dc6f4c1517848119e0520a4b` | `e4bb8c326137ebb4903aad98d72592e8b6858c82dc6f4c1517848119e0520a4b` | same |
| run_alphafold.py SHA-256 | `c62bfaca9476c57c519429abc7f57d8db05165487165cbb463308e98b5f7ace4` | `c62bfaca9476c57c519429abc7f57d8db05165487165cbb463308e98b5f7ace4` | same |
| buckets | `null` | `[1280]`<br>`[1536]`<br>`[2048]`<br>`[2560]`<br>`[3072]` | intended |
| save_embeddings | `false` | `false` | same |
| recycles, diffusion samples | `[null, null]` | `[null, null]` | same |
| per-process timeout (min), entry, log_compiles, order | `[180.0, true, true, "tokens"]` | `[240.0, true, true, "tokens"]` | intended |
| input manifest | `inputs/manifest.csv` | `inputs/manifest.csv` | same |
| seeds per process | `1` | `1` | same |
| run_alphafold command | `cd third_party/alphafold3 && JAX_PLATFORMS=cuda XLA_FLAGS=--xla_gpu_enable_triton_gemm=false XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_CLIENT_MEM_FRACTION=0.95 JAX_DEFAULT_MATMUL_PRECISION=highest AF3_FU13_BFLOAT16=none JAX_LOG_COMPILES=1 JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none AF3_ENTRY_STATS=<target>/af3_entry_stats.json .venv/bin/python ../../harness/af3_entry.py --json_path=<target>/work/input_seeds.json --output_dir=<target>/af3_output '--model_dir=<model_dir>' --jax_backend=gpu --flash_attention_implementation=xla --run_data_pipeline=false --jax_compilation_cache_dir=<cache>` | `cd third_party/alphafold3 && JAX_PLATFORMS=cuda XLA_FLAGS=--xla_gpu_enable_triton_gemm=false XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_CLIENT_MEM_FRACTION=0.95 JAX_DEFAULT_MATMUL_PRECISION=highest AF3_FU13_BFLOAT16=none JAX_LOG_COMPILES=1 JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none AF3_ENTRY_STATS=<target>/af3_entry_stats.json .venv/bin/python ../../harness/af3_entry.py --json_path=<target>/work/input_seeds.json --output_dir=<target>/af3_output '--model_dir=<model_dir>' --jax_backend=gpu --flash_attention_implementation=xla --run_data_pipeline=false --jax_compilation_cache_dir=<cache>` | same |
| repetitions of the arm (r = fresh, w = warm rerun) | `r1, r2` | `r1` | intended |
| seeds of the arm | `1 to 5` | `1 to 1` | intended |
| image (as the wrapper log printed it for each session) | `ubuntu-os-accelerator-images/ubuntu-accelerator-2204-amd64-with-nvidia-580 (60 sessions)` | `af2-tpu-benchmark/af3-accel-2204-nvidia-580 (set at launch)` | intended |
| Eigen source of the AlphaFold3 build | `archive 3.4.0 commit 3147391d946bb4b6c68edd901f2add6ac1f31f8c` | `archive 3.4.0 commit 3147391d946bb4b6c68edd901f2add6ac1f31f8c` | same |
| uv release and CPython (job.log; the plan key where it is set) | `uv 0.13.7, CPython 3.12.16` | `the newest uv release and CPython 3.12 of the day (no python_install key)` | intended |
| python_install plan key (python_install.json) | `none` | `none` | same |
| entry, log_compiles, order (without the per-process timeout) | `[true, true, "tokens"]` | `[true, true, "tokens"]` | same |

## GTf against GTf (19 recorded sessions, 5 plans)

| setting | recorded | planned | |
|---|---|---|---|
| platform | `l4` | `l4` | same |
| provisioning | `standard` | `standard` | same |
| weights | `gcs` | `gcs` | same |
| machine type | `g2-standard-8` | `g2-standard-8` | same |
| label | `trf` | `mlf` | intended |
| config name | `l4_triton_fu24_f32` | `l4_triton_fu24_f32` | same |
| config description | `NVIDIA L4, Triton flash attention, float32 trunk (bfloat16 none, matmuls highest; follow-up 24, GTf)` | `NVIDIA L4, Triton flash attention, float32 trunk (bfloat16 none, matmuls highest; follow-up 24, GTf)` | same |
| config (harness/configs.yaml entry, without its description) | `{"env": {"AF3_FU13_BFLOAT16": "none", "JAX_DEFAULT_MATMUL_PRECISION": "highest", "JAX_PLATFORMS": "cuda", "XLA_CLIENT_MEM_FRACTION": "0.95", "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false", "XLA_PYTHON_CLIENT_PREALLOCATE": "true"}, "flash_attention_implementation": "triton", "jax_backend": "gpu"}` | `{"env": {"AF3_FU13_BFLOAT16": "none", "JAX_DEFAULT_MATMUL_PRECISION": "highest", "JAX_PLATFORMS": "cuda", "XLA_CLIENT_MEM_FRACTION": "0.95", "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false", "XLA_PYTHON_CLIENT_PREALLOCATE": "true"}, "flash_attention_implementation": "triton", "jax_backend": "gpu"}` | same |
| environment (xla_env) | `{"JAX_DEFAULT_MATMUL_PRECISION": "highest", "JAX_LOG_COMPILES": "1", "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": "none", "JAX_PLATFORMS": "cuda", "XLA_CLIENT_MEM_FRACTION": "0.95", "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false", "XLA_PYTHON_CLIENT_PREALLOCATE": "true"}` | `{"JAX_DEFAULT_MATMUL_PRECISION": "highest", "JAX_LOG_COMPILES": "1", "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": "none", "JAX_PLATFORMS": "cuda", "XLA_CLIENT_MEM_FRACTION": "0.95", "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false", "XLA_PYTHON_CLIENT_PREALLOCATE": "true"}` | same |
| software stack (jax, jaxlib, libtpu or jax-cuda12 plugin and pjrt) | `{"jax": "0.10.2", "jax-cuda12-pjrt": "0.10.2", "jax-cuda12-plugin": "0.10.2", "jaxlib": "0.10.2"}` | `{"jax": "0.10.2", "jax-cuda12-pjrt": "0.10.2", "jax-cuda12-plugin": "0.10.2", "jaxlib": "0.10.2"}` | same |
| AlphaFold3 commit | `85c4d20505fd5cef05eac22b534d4e793971ae69` | `85c4d20505fd5cef05eac22b534d4e793971ae69` | same |
| af3_tpu.patch SHA-256 | `e4bb8c326137ebb4903aad98d72592e8b6858c82dc6f4c1517848119e0520a4b` | `e4bb8c326137ebb4903aad98d72592e8b6858c82dc6f4c1517848119e0520a4b` | same |
| run_alphafold.py SHA-256 | `c62bfaca9476c57c519429abc7f57d8db05165487165cbb463308e98b5f7ace4` | `c62bfaca9476c57c519429abc7f57d8db05165487165cbb463308e98b5f7ace4` | same |
| buckets | `null` | `[1280]`<br>`[1536]`<br>`[2048]`<br>`[2560]`<br>`[3072]` | intended |
| save_embeddings | `false` | `false` | same |
| recycles, diffusion samples | `[null, null]` | `[null, null]` | same |
| per-process timeout (min), entry, log_compiles, order | `[180.0, true, true, "tokens"]` | `[240.0, true, true, "tokens"]` | intended |
| input manifest | `inputs/manifest.csv` | `inputs/manifest.csv` | same |
| seeds per process | `1` | `1` | same |
| run_alphafold command | `cd third_party/alphafold3 && JAX_PLATFORMS=cuda XLA_FLAGS=--xla_gpu_enable_triton_gemm=false XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_CLIENT_MEM_FRACTION=0.95 JAX_DEFAULT_MATMUL_PRECISION=highest AF3_FU13_BFLOAT16=none JAX_LOG_COMPILES=1 JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none AF3_ENTRY_STATS=<target>/af3_entry_stats.json .venv/bin/python ../../harness/af3_entry.py --json_path=<target>/work/input_seeds.json --output_dir=<target>/af3_output '--model_dir=<model_dir>' --jax_backend=gpu --flash_attention_implementation=triton --run_data_pipeline=false --jax_compilation_cache_dir=<cache>` | `cd third_party/alphafold3 && JAX_PLATFORMS=cuda XLA_FLAGS=--xla_gpu_enable_triton_gemm=false XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_CLIENT_MEM_FRACTION=0.95 JAX_DEFAULT_MATMUL_PRECISION=highest AF3_FU13_BFLOAT16=none JAX_LOG_COMPILES=1 JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none AF3_ENTRY_STATS=<target>/af3_entry_stats.json .venv/bin/python ../../harness/af3_entry.py --json_path=<target>/work/input_seeds.json --output_dir=<target>/af3_output '--model_dir=<model_dir>' --jax_backend=gpu --flash_attention_implementation=triton --run_data_pipeline=false --jax_compilation_cache_dir=<cache>` | same |
| repetitions of the arm (r = fresh, w = warm rerun) | `r1` | `r1` | same |
| seeds of the arm | `1 to 5` | `1 to 1` | intended |
| image (as the wrapper log printed it for each session) | `af2-tpu-benchmark/af3-accel-2204-nvidia-580 (19 sessions)` | `af2-tpu-benchmark/af3-accel-2204-nvidia-580 (set at launch)` | intended |
| Eigen source of the AlphaFold3 build | `archive 3.4.0 commit 3147391d946bb4b6c68edd901f2add6ac1f31f8c` | `archive 3.4.0 commit 3147391d946bb4b6c68edd901f2add6ac1f31f8c` | same |
| uv release and CPython (job.log; the plan key where it is set) | `uv 0.13.12, CPython 3.12.16` | `the newest uv release and CPython 3.12 of the day (no python_install key)` | intended |
| python_install plan key (python_install.json) | `none` | `none` | same |
| entry, log_compiles, order (without the per-process timeout) | `[true, true, "tokens"]` | `[true, true, "tokens"]` | same |

## Af against Af (15 recorded sessions, 9 plans)

| setting | recorded | planned | |
|---|---|---|---|
| platform | `a100` | `a100` | same |
| provisioning | `spot` | `spot` | same |
| weights | `gcs` | `gcs` | same |
| machine type | `a2-ultragpu-1g` | `a2-ultragpu-1g` | same |
| label | `f32` | `mlf` | intended |
| config name | `a100_xla_fu14_f32` | `a100_xla_fu14_f32` | same |
| config description | `NVIDIA A100 80 GB, XLA attention, float32 trunk (bfloat16 none, matmuls highest; follow-up 14, Af)` | `NVIDIA A100 80 GB, XLA attention, float32 trunk (bfloat16 none, matmuls highest; follow-up 14, Af)` | same |
| config (harness/configs.yaml entry, without its description) | `{"env": {"AF3_FU13_BFLOAT16": "none", "JAX_DEFAULT_MATMUL_PRECISION": "highest", "JAX_PLATFORMS": "cuda", "XLA_CLIENT_MEM_FRACTION": "0.95", "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false", "XLA_PYTHON_CLIENT_PREALLOCATE": "true"}, "flash_attention_implementation": "xla", "jax_backend": "gpu"}` | `{"env": {"AF3_FU13_BFLOAT16": "none", "JAX_DEFAULT_MATMUL_PRECISION": "highest", "JAX_PLATFORMS": "cuda", "XLA_CLIENT_MEM_FRACTION": "0.95", "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false", "XLA_PYTHON_CLIENT_PREALLOCATE": "true"}, "flash_attention_implementation": "xla", "jax_backend": "gpu"}` | same |
| environment (xla_env) | `{"JAX_DEFAULT_MATMUL_PRECISION": "highest", "JAX_LOG_COMPILES": "1", "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": "none", "JAX_PLATFORMS": "cuda", "XLA_CLIENT_MEM_FRACTION": "0.95", "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false", "XLA_PYTHON_CLIENT_PREALLOCATE": "true"}` | `{"JAX_DEFAULT_MATMUL_PRECISION": "highest", "JAX_LOG_COMPILES": "1", "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": "none", "JAX_PLATFORMS": "cuda", "XLA_CLIENT_MEM_FRACTION": "0.95", "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false", "XLA_PYTHON_CLIENT_PREALLOCATE": "true"}` | same |
| software stack (jax, jaxlib, libtpu or jax-cuda12 plugin and pjrt) | `{"jax": "0.10.2", "jax-cuda12-pjrt": "0.10.2", "jax-cuda12-plugin": "0.10.2", "jaxlib": "0.10.2"}` | `{"jax": "0.10.2", "jax-cuda12-pjrt": "0.10.2", "jax-cuda12-plugin": "0.10.2", "jaxlib": "0.10.2"}` | same |
| AlphaFold3 commit | `85c4d20505fd5cef05eac22b534d4e793971ae69` | `85c4d20505fd5cef05eac22b534d4e793971ae69` | same |
| af3_tpu.patch SHA-256 | `e4bb8c326137ebb4903aad98d72592e8b6858c82dc6f4c1517848119e0520a4b` | `e4bb8c326137ebb4903aad98d72592e8b6858c82dc6f4c1517848119e0520a4b` | same |
| run_alphafold.py SHA-256 | `c62bfaca9476c57c519429abc7f57d8db05165487165cbb463308e98b5f7ace4` | `c62bfaca9476c57c519429abc7f57d8db05165487165cbb463308e98b5f7ace4` | same |
| buckets | `null` | `[1280]`<br>`[1536]`<br>`[2048]`<br>`[2560]`<br>`[3072]`<br>`[3584]`<br>`[4096]`<br>`[4608]`<br>`[5120]` | intended |
| save_embeddings | `false` | `false` | same |
| recycles, diffusion samples | `[null, null]` | `[null, null]` | same |
| per-process timeout (min), entry, log_compiles, order | `[180.0, true, true, "tokens"]` | `[240.0, true, true, "tokens"]` | intended |
| input manifest | `inputs/manifest.csv` | `inputs/manifest.csv` | same |
| seeds per process | `1` | `1` | same |
| run_alphafold command | `cd third_party/alphafold3 && JAX_PLATFORMS=cuda XLA_FLAGS=--xla_gpu_enable_triton_gemm=false XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_CLIENT_MEM_FRACTION=0.95 JAX_DEFAULT_MATMUL_PRECISION=highest AF3_FU13_BFLOAT16=none JAX_LOG_COMPILES=1 JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none AF3_ENTRY_STATS=<target>/af3_entry_stats.json .venv/bin/python ../../harness/af3_entry.py --json_path=<target>/work/input_seeds.json --output_dir=<target>/af3_output '--model_dir=<model_dir>' --jax_backend=gpu --flash_attention_implementation=xla --run_data_pipeline=false --jax_compilation_cache_dir=<cache>` | `cd third_party/alphafold3 && JAX_PLATFORMS=cuda XLA_FLAGS=--xla_gpu_enable_triton_gemm=false XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_CLIENT_MEM_FRACTION=0.95 JAX_DEFAULT_MATMUL_PRECISION=highest AF3_FU13_BFLOAT16=none JAX_LOG_COMPILES=1 JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none AF3_ENTRY_STATS=<target>/af3_entry_stats.json .venv/bin/python ../../harness/af3_entry.py --json_path=<target>/work/input_seeds.json --output_dir=<target>/af3_output '--model_dir=<model_dir>' --jax_backend=gpu --flash_attention_implementation=xla --run_data_pipeline=false --jax_compilation_cache_dir=<cache>` | same |
| repetitions of the arm (r = fresh, w = warm rerun) | `r1` | `r1` | same |
| seeds of the arm | `1 to 5` | `1 to 1` | intended |
| image (as the wrapper log printed it for each session) | `af2-tpu-benchmark/af3-accel-2204-nvidia-580 (2 sessions)`<br>`ubuntu-os-accelerator-images/ubuntu-accelerator-2204-amd64-with-nvidia-580 (13 sessions)` | `af2-tpu-benchmark/af3-accel-2204-nvidia-580 (set at launch)` | intended |
| Eigen source of the AlphaFold3 build | `archive 3.4.0 commit 3147391d946bb4b6c68edd901f2add6ac1f31f8c` | `archive 3.4.0 commit 3147391d946bb4b6c68edd901f2add6ac1f31f8c` | same |
| uv release and CPython (job.log; the plan key where it is set) | `uv 0.13.8, CPython 3.12.16` | `the newest uv release and CPython 3.12 of the day (no python_install key)` | intended |
| python_install plan key (python_install.json) | `none` | `none` | same |
| entry, log_compiles, order (without the per-process timeout) | `[true, true, "tokens"]` | `[true, true, "tokens"]` | same |

## Hf against Hf (10 recorded sessions, 9 plans)

| setting | recorded | planned | |
|---|---|---|---|
| platform | `h100` | `h100` | same |
| provisioning | `spot` | `spot` | same |
| weights | `gcs` | `gcs` | same |
| machine type | `a3-highgpu-1g` | `a3-highgpu-1g` | same |
| label | `f32` | `mlf` | intended |
| config name | `h100_xla_fu14_f32` | `h100_xla_fu14_f32` | same |
| config description | `NVIDIA H100 80 GB, XLA attention, float32 trunk (bfloat16 none, matmuls highest; follow-up 14, Hf)` | `NVIDIA H100 80 GB, XLA attention, float32 trunk (bfloat16 none, matmuls highest; follow-up 14, Hf)` | same |
| config (harness/configs.yaml entry, without its description) | `{"env": {"AF3_FU13_BFLOAT16": "none", "JAX_DEFAULT_MATMUL_PRECISION": "highest", "JAX_PLATFORMS": "cuda", "XLA_CLIENT_MEM_FRACTION": "0.95", "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false", "XLA_PYTHON_CLIENT_PREALLOCATE": "true"}, "flash_attention_implementation": "xla", "jax_backend": "gpu"}` | `{"env": {"AF3_FU13_BFLOAT16": "none", "JAX_DEFAULT_MATMUL_PRECISION": "highest", "JAX_PLATFORMS": "cuda", "XLA_CLIENT_MEM_FRACTION": "0.95", "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false", "XLA_PYTHON_CLIENT_PREALLOCATE": "true"}, "flash_attention_implementation": "xla", "jax_backend": "gpu"}` | same |
| environment (xla_env) | `{"JAX_DEFAULT_MATMUL_PRECISION": "highest", "JAX_LOG_COMPILES": "1", "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": "none", "JAX_PLATFORMS": "cuda", "XLA_CLIENT_MEM_FRACTION": "0.95", "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false", "XLA_PYTHON_CLIENT_PREALLOCATE": "true"}` | `{"JAX_DEFAULT_MATMUL_PRECISION": "highest", "JAX_LOG_COMPILES": "1", "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": "none", "JAX_PLATFORMS": "cuda", "XLA_CLIENT_MEM_FRACTION": "0.95", "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false", "XLA_PYTHON_CLIENT_PREALLOCATE": "true"}` | same |
| software stack (jax, jaxlib, libtpu or jax-cuda12 plugin and pjrt) | `{"jax": "0.10.2", "jax-cuda12-pjrt": "0.10.2", "jax-cuda12-plugin": "0.10.2", "jaxlib": "0.10.2"}` | `{"jax": "0.10.2", "jax-cuda12-pjrt": "0.10.2", "jax-cuda12-plugin": "0.10.2", "jaxlib": "0.10.2"}` | same |
| AlphaFold3 commit | `85c4d20505fd5cef05eac22b534d4e793971ae69` | `85c4d20505fd5cef05eac22b534d4e793971ae69` | same |
| af3_tpu.patch SHA-256 | `e4bb8c326137ebb4903aad98d72592e8b6858c82dc6f4c1517848119e0520a4b` | `e4bb8c326137ebb4903aad98d72592e8b6858c82dc6f4c1517848119e0520a4b` | same |
| run_alphafold.py SHA-256 | `c62bfaca9476c57c519429abc7f57d8db05165487165cbb463308e98b5f7ace4` | `c62bfaca9476c57c519429abc7f57d8db05165487165cbb463308e98b5f7ace4` | same |
| buckets | `null` | `[1280]`<br>`[1536]`<br>`[2048]`<br>`[2560]`<br>`[3072]`<br>`[3584]`<br>`[4096]`<br>`[4608]`<br>`[5120]` | intended |
| save_embeddings | `false` | `false` | same |
| recycles, diffusion samples | `[null, null]` | `[null, null]` | same |
| per-process timeout (min), entry, log_compiles, order | `[180.0, true, true, "tokens"]` | `[240.0, true, true, "tokens"]` | intended |
| input manifest | `inputs/manifest.csv` | `inputs/manifest.csv` | same |
| seeds per process | `1` | `1` | same |
| run_alphafold command | `cd third_party/alphafold3 && JAX_PLATFORMS=cuda XLA_FLAGS=--xla_gpu_enable_triton_gemm=false XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_CLIENT_MEM_FRACTION=0.95 JAX_DEFAULT_MATMUL_PRECISION=highest AF3_FU13_BFLOAT16=none JAX_LOG_COMPILES=1 JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none AF3_ENTRY_STATS=<target>/af3_entry_stats.json .venv/bin/python ../../harness/af3_entry.py --json_path=<target>/work/input_seeds.json --output_dir=<target>/af3_output '--model_dir=<model_dir>' --jax_backend=gpu --flash_attention_implementation=xla --run_data_pipeline=false --jax_compilation_cache_dir=<cache>` | `cd third_party/alphafold3 && JAX_PLATFORMS=cuda XLA_FLAGS=--xla_gpu_enable_triton_gemm=false XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_CLIENT_MEM_FRACTION=0.95 JAX_DEFAULT_MATMUL_PRECISION=highest AF3_FU13_BFLOAT16=none JAX_LOG_COMPILES=1 JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none AF3_ENTRY_STATS=<target>/af3_entry_stats.json .venv/bin/python ../../harness/af3_entry.py --json_path=<target>/work/input_seeds.json --output_dir=<target>/af3_output '--model_dir=<model_dir>' --jax_backend=gpu --flash_attention_implementation=xla --run_data_pipeline=false --jax_compilation_cache_dir=<cache>` | same |
| repetitions of the arm (r = fresh, w = warm rerun) | `r1` | `r1` | same |
| seeds of the arm | `1 to 5` | `1 to 1` | intended |
| image (as the wrapper log printed it for each session) | `ubuntu-os-accelerator-images/ubuntu-accelerator-2204-amd64-with-nvidia-580 (10 sessions)` | `af2-tpu-benchmark/af3-accel-2204-nvidia-580 (set at launch)` | intended |
| Eigen source of the AlphaFold3 build | `archive 3.4.0 commit 3147391d946bb4b6c68edd901f2add6ac1f31f8c` | `archive 3.4.0 commit 3147391d946bb4b6c68edd901f2add6ac1f31f8c` | same |
| uv release and CPython (job.log; the plan key where it is set) | `uv 0.13.8, CPython 3.12.16` | `the newest uv release and CPython 3.12 of the day (no python_install key)` | intended |
| python_install plan key (python_install.json) | `none` | `none` | same |
| entry, log_compiles, order (without the per-process timeout) | `[true, true, "tokens"]` | `[true, true, "tokens"]` | same |

Settings that differ beyond the allowed ones: 0
