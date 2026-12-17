# Follow-up 32: settings of Cf against C (harness/plans/config_diff_f32c.py)

Source arm: as recorded in the C sessions of follow-up 4 and follow-up 26. New arm: as its plans, harness/configs.yaml, harness/run_af3.py and cloud/af3_run.sh resolve them, with the provisioning of item f (Spot). Allowed differences: the label, the configuration name and description, the two settings this follow-up adds (AF3_FU13_BFLOAT16, JAX_DEFAULT_MATMUL_PRECISION), the seeds, the repetitions and the per-process timeout, which item f sets from the size of the single process of each part. Rows marked "without the follow-up 32 settings" compare the configuration, the environment and the command again with both settings removed from both sides, and must be the same; so must the last row, the per-process arguments without the timeout.

## Cf against C (108 source sessions, 120 plans)

Both settings in every plan's environment: yes (as intended)

| setting | source arm (recorded) | new arm (planned) | |
|---|---|---|---|
| platform | `cpu` | `cpu` | same |
| provisioning | `spot` | `spot` | same |
| weights | `gcs` | `gcs` | same |
| machine type | `n2-highmem-16` | `n2-highmem-16` | same |
| image | `ubuntu-os-cloud/ubuntu-2204-lts` | `ubuntu-os-cloud/ubuntu-2204-lts` | same |
| label | `cpu60`<br>`rcc` | `f32c` | intended |
| config name | `cpu_xla` | `cpu_xla_f32` | intended |
| config description | `CPU only, XLA attention` | `CPU only, XLA attention, float32 trunk (bfloat16 none, matmuls highest; follow-up 32, Cf)` | intended |
| config (harness/configs.yaml entry, without its description) | `{"env": {"JAX_PLATFORMS": "cpu"}, "flash_attention_implementation": "xla", "jax_backend": "cpu"}` | `{"env": {"AF3_FU13_BFLOAT16": "none", "JAX_DEFAULT_MATMUL_PRECISION": "highest", "JAX_PLATFORMS": "cpu"}, "flash_attention_implementation": "xla", "jax_backend": "cpu"}` | intended |
| environment (xla_env) | `{"JAX_LOG_COMPILES": "1", "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": "none", "JAX_PLATFORMS": "cpu"}` | `{"JAX_DEFAULT_MATMUL_PRECISION": "highest", "JAX_LOG_COMPILES": "1", "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": "none", "JAX_PLATFORMS": "cpu"}` | intended |
| software stack (jax, jaxlib, libtpu or jax-cuda12 plugin and pjrt) | `{"jax": "0.10.2", "jax-cuda12-pjrt": "0.10.2", "jax-cuda12-plugin": "0.10.2", "jaxlib": "0.10.2"}` | `{"jax": "0.10.2", "jax-cuda12-pjrt": "0.10.2", "jax-cuda12-plugin": "0.10.2", "jaxlib": "0.10.2"}` | same |
| AlphaFold3 commit | `85c4d20505fd5cef05eac22b534d4e793971ae69` | `85c4d20505fd5cef05eac22b534d4e793971ae69` | same |
| af3_tpu.patch SHA-256 | `e4bb8c326137ebb4903aad98d72592e8b6858c82dc6f4c1517848119e0520a4b` | `e4bb8c326137ebb4903aad98d72592e8b6858c82dc6f4c1517848119e0520a4b` | same |
| run_alphafold.py SHA-256 | `c62bfaca9476c57c519429abc7f57d8db05165487165cbb463308e98b5f7ace4` | `c62bfaca9476c57c519429abc7f57d8db05165487165cbb463308e98b5f7ace4` | same |
| buckets | `null` | `null` | same |
| save_embeddings | `false` | `false` | same |
| recycles, diffusion samples | `[null, null]` | `[null, null]` | same |
| per-process timeout (min), entry, log_compiles, order | `[180.0, true, true, "tokens"]`<br>`[340.0, true, true, "tokens"]`<br>`[390.0, true, true, "tokens"]`<br>`[630.0, true, true, "tokens"]`<br>`[760.0, true, true, "tokens"]` | `[180.0, true, true, "tokens"]`<br>`[220.0, true, true, "tokens"]`<br>`[430.0, true, true, "tokens"]`<br>`[810.0, true, true, "tokens"]` | intended |
| input manifest | `inputs/manifest.csv` | `inputs/manifest.csv` | same |
| seeds per process | `1` | `1` | same |
| run_alphafold command | `cd third_party/alphafold3 && JAX_PLATFORMS=cpu JAX_LOG_COMPILES=1 JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none AF3_ENTRY_STATS=<target>/af3_entry_stats.json .venv/bin/python ../../harness/af3_entry.py --json_path=<target>/work/input_seeds.json --output_dir=<target>/af3_output '--model_dir=<model_dir>' --jax_backend=cpu --flash_attention_implementation=xla --run_data_pipeline=false --jax_compilation_cache_dir=<cache>` | `cd third_party/alphafold3 && JAX_PLATFORMS=cpu JAX_DEFAULT_MATMUL_PRECISION=highest AF3_FU13_BFLOAT16=none JAX_LOG_COMPILES=1 JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none AF3_ENTRY_STATS=<target>/af3_entry_stats.json .venv/bin/python ../../harness/af3_entry.py --json_path=<target>/work/input_seeds.json --output_dir=<target>/af3_output '--model_dir=<model_dir>' --jax_backend=cpu --flash_attention_implementation=xla --run_data_pipeline=false --jax_compilation_cache_dir=<cache>` | intended |
| repetitions of the arm (r = fresh, w = warm rerun) | `r1, r2` | `r1` | intended |
| seeds of the arm | `1 to 2` | `1 to 2` | same |
| config (harness/configs.yaml entry, without its description), without the follow-up 32 settings | `{"env": {"JAX_PLATFORMS": "cpu"}, "flash_attention_implementation": "xla", "jax_backend": "cpu"}` | `{"env": {"JAX_PLATFORMS": "cpu"}, "flash_attention_implementation": "xla", "jax_backend": "cpu"}` | same |
| environment (xla_env), without the follow-up 32 settings | `{"JAX_LOG_COMPILES": "1", "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": "none", "JAX_PLATFORMS": "cpu"}` | `{"JAX_LOG_COMPILES": "1", "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": "none", "JAX_PLATFORMS": "cpu"}` | same |
| run_alphafold command, without the follow-up 32 settings | `cd third_party/alphafold3 && JAX_PLATFORMS=cpu JAX_LOG_COMPILES=1 JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none AF3_ENTRY_STATS=<target>/af3_entry_stats.json .venv/bin/python ../../harness/af3_entry.py --json_path=<target>/work/input_seeds.json --output_dir=<target>/af3_output '--model_dir=<model_dir>' --jax_backend=cpu --flash_attention_implementation=xla --run_data_pipeline=false --jax_compilation_cache_dir=<cache>` | `cd third_party/alphafold3 && JAX_PLATFORMS=cpu JAX_LOG_COMPILES=1 JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none AF3_ENTRY_STATS=<target>/af3_entry_stats.json .venv/bin/python ../../harness/af3_entry.py --json_path=<target>/work/input_seeds.json --output_dir=<target>/af3_output '--model_dir=<model_dir>' --jax_backend=cpu --flash_attention_implementation=xla --run_data_pipeline=false --jax_compilation_cache_dir=<cache>` | same |
| entry, log_compiles, order (without the per-process timeout) | `[true, true, "tokens"]` | `[true, true, "tokens"]` | same |

Settings that differ beyond the allowed ones: 0
