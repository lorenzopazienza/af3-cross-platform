# Building the Zenodo release (runbook)

The first build (Part B) ran on 2026-11-09 from commit `366159b`, then tagged `zenodo-v1` (freeze `689230120499`, 295 sessions; R1 9 archives and 35 files,
R2 36 archives and 76 files; row of section 10 of 2026-11-09) and is uploaded to the two drafts, which are not published. This
release (Part A) brings both drafts to the final freeze `4ec185c5`, 439 sessions, before the arXiv preprint: incrementally, so that
only the new and changed files are built and uploaded. This release moves the tag `zenodo-v1` to its own commit, and R1 gains a
copy of the code at that commit. Part C says how a later version is made the same way. Part D is version 2 of both records
(2026-11-30), which goes with version 2 of the arXiv preprint. Part E is version 3, which adds follow-ups 22 to 28 with a
new freeze and goes with version 3 of the preprint.

**The release of 2026-11-25.** Part A was prepared on 2026-11-17 and not run. It runs on 2026-11-25 with follow-ups 17 to 21
added as a second batch, `followups1721` (the final freeze `d706dffc`, 607 sessions; `LATER_LABELS` in `release.py`), so both
batches are built and uploaded at once. Wherever the steps below name the batch, use `followups1316,followups1721`
(`vm-lists --batch`, `BATCH=` of `vm_steps.sh`, `archives --batch`); the scan, the bundle and the copies take the new
archives and the new freeze folder `results/freeze/followups1721_20261125/` too. New: R1 `session_records_followups1721.tar.gz`
(laptop) and `outside_freeze_records_followups1721.tar.gz` (VM, 882 sessions at most); R2 `af3_fu17_21.tar.gz` (structures,
ranking summaries, terms and logs of the five follow-ups) and `af3_fu17_v6fd_full_outputs.tar.gz` (every output file of the
20 processes of follow-up 17's check 5). The full confidences and `*_data.json` of follow-ups 17 to 21 stay out (decision of
2026-11-25: R2 would pass 50 GB with them). Expected: R1 49 files, R2 93 files with the supplement, about 46.5 GB; the VM
copies the 312 sessions of both batches with every file, so its boot disk is 300 GB; about 2.5 h on the VM. The commands
as run that day are in its row of section 10.

Commands are written out in full for zsh on the laptop, from the repository root. Steps marked VM run on the VM
through `gcloud compute ssh --command`. Lorenzo runs every step that creates or deletes a cloud resource, and every step on
Zenodo. Nothing here publishes: Lorenzo publishes by hand after checking each draft.

The two DOIs are reserved (drafts, not published): R1 `10.5281/zenodo.24057470`, R2 `10.5281/zenodo.24057544`; they are already in
`scripts/release/records/{R1,R2}/README.md` and `zenodo.json`.

# Part A. This release: freeze 4ec185c5 (follow-ups 13 to 16, `memlimit_ah`, `warm_th`), incremental

What changes, against the drafts as uploaded on 2026-11-09 (`results/release/vm_build_20261109/`, the `--previous` of A7):

- **New archives** (one table entry per label, `LATER_LABELS` in `release.py`): R1 `session_records_followups1316.tar.gz`
  (laptop) and `outside_freeze_records_followups1316.tar.gz` (VM, 247 sessions outside the freeze, records only); R1
  `code_alphafold-on-tpu_zenodo-v1.tar.gz` (laptop; decision D5 of 2026-11-18): `git archive` of the commit tagged `zenodo-v1`,
  every file under `alphafold-on-tpu-zenodo-v1/`, byte for byte and never redacted, without `paper/assets/` (in R2, below), with
  `CODE_COMMIT.txt` giving the full hash (`CODE_TAG`, `CODE_ALLOWED` and `check_code_file()` in `release.py`); R2
  `af3_fu13.tar.gz`, `af3_fu14.tar.gz`, `af3_rcx.tar.gz`, `af3_hlo.tar.gz`, `hlo_xla_dumps.tar.gz` and
  `af3_memlimit_ah_warm_th.tar.gz` (VM). One output archive per follow-up (structures, full confidences and logs together), the
  two later measurements in one, so that R2 stays at 88 files before the supplement. The layer captures of follow-up 13 are left out (decision of
  2026-11-17: they compress only to 0.80 under gzip, 5.15 GiB, and R2 would pass 50 GB with them; R2's README says so).
- **Rebuilt, so replaced:** `freeze.tar.gz` (the new freeze folder), `session_lists_launch_records.tar.gz` (the launches since
  2026-11-09) and `analysis_outputs.tar.gz` (the analyses since 8 November and the paper's `paper/assets/` from the tagged paper
  commit, `--paper_ref zenodo-v1`; the ISC draft's `results/paper_assets_isc/` is left out), with the plain files (READMEs, licences,
  `REDACTIONS.tsv`, the `release_*` lists, `SHA256SUMS`).
- **Kept byte for byte, not rebuilt on the VM and not uploaded again:** every other archive of the first build. The laptop rebuilds
  its own archives anyway (minutes); A7 compares each with the draft's SHA-256 and marks it keep or replace.
- **The paper's supplement** (decision of 2026-11-21): the PDF `Pazienza_AlphaFold3_cross_platform_reproducibility_supplement.pdf` goes in R2 as a plain file
  (`sums --supplement`, A7), not in R1: its tables and figures are computed from AlphaFold 3 outputs, like `paper/assets/`, so it
  is released under the Output Terms. It is compiled on branch `paper` after the last change to the paper. R2 has 89 files with it.
- **Before the VM:** the hlo dumps were checked for the model weights (none: `records/LICENCES.md`, last section, which also
  holds the open licence point of the dumps); the systemd unit names of the new job logs no longer stop the build; 110 new wrapper
  logs with the account address are on `records/redact_email_paths.txt`.

Before A1: commit the two commits of the release on `main` (the paper's assets and their tools, then the release), then move the
tag to the release commit: `git tag -f -a zenodo-v1 -m "Zenodo release, freeze 4ec185c5, arXiv version"`; build from that tag.
The tag named commit `366159b` (the first build) until then. The paper's assets are on `main` at that commit (its text is on arXiv only), so
the same tag gives the code copy (`--code_ref zenodo-v1`) and `paper/assets/` (`--paper_ref zenodo-v1`); there is no paper
tag. The tag is pushed with `main` to the public repository (publication plan, phase 3: `git push origin zenodo-v1`), not
before. The READMEs name `zenodo-v1`.

## A1. Laptop: keep the first build's lists, list the bucket, inventory, layout, scan

```
mkdir -p results/release/zenodo-v1
cp -Rp results/release/inventory results/release/layout.md results/release/layout.csv results/release/zenodo-v1/
gcloud storage ls -l -r 'gs://af2-tpu-benchmark-af3-results/af3/**' > results/release/inventory/bucket_listing.txt
python3 scripts/release/release.py inventory
python3 scripts/release/release.py layout
python3 scripts/release/release.py scan --root results/af3 --out $HOME/af3_release_1316_scan --archives freeze.tar.gz,session_lists_launch_records.tar.gz,analysis_outputs.tar.gz,session_records_followups1316.tar.gz,outside_freeze_records_followups1316.tar.gz,af3_fu13.tar.gz,af3_fu14.tar.gz,af3_rcx.tar.gz,af3_hlo.tar.gz,hlo_xla_dumps.tar.gz,af3_memlimit_ah_warm_th.tar.gz
```

The listing only reads the bucket (a few minutes; about 485,000 objects). Expected: `inventory` exits 0, with 247 sessions of kind
`outside_followups1316` at most (the local estimate of 2026-11-17 found 247; launches that wrote nothing to the bucket have no
line) and no unmapped session; if it exits 2, `unmapped_sessions.csv` lists them: stop, map each to its row in its
`LATER_LABELS` entry or decide that it stays out, do not guess. `layout` puts R1 at 12 archives and 43 files and R2 at 42 archives and
89 files (88 and the supplement), about 45.8 GB by its ratios (A7 measures about 44.6 GB: the first build's R2 archives are smaller than the estimate). `scan` takes about 4 minutes and exits 0 with the counts of the row (home paths, the account in 312 wrapper
logs, bare NAS host names in 4 analysis files; no other address, no private IPv4 address, no secret).

## A2. Laptop: build the archives made locally

```
python3 scripts/release/release.py build --root results/af3 --out $HOME/af3_release_1316 --archives $(python3 scripts/release/release.py archives --built_on laptop) --code_ref zenodo-v1 --paper_ref zenodo-v1
python3 scripts/release/release.py verify --out $HOME/af3_release_1316
```

Expected: 9 R1 archives and 5 R2 archives, "verify: OK", about 15 minutes, about 2 GB free needed. `verify` also compares the
code copy with the commit its `CODE_COMMIT.txt` names, file by file. A file of the commit that guard() would refuse or redact and
that `CODE_ALLOWED` does not list stops the build: look at it, then change it in a new commit (and move the tag) or list it with
a reason. Of these, the four input
archives, `session_records.tar.gz`, `session_records_followups.tar.gz` and the four pipeline archives of R2 should have the
SHA-256 of the first build (A7 checks it and marks them keep).

## A3. Laptop: the bundle the VM needs

```
mkdir -p $HOME/af3_release_bundle_1316
python3 scripts/release/release.py vm-lists --batch followups1316 --out $HOME/af3_release_bundle_1316
COPYFILE_DISABLE=1 tar czf $HOME/af3_release_bundle_1316/repo.tgz scripts/release LICENSES results/freeze/followups1316_20261117/sessions.tsv results/freeze/followups1316_20261117/comparison.tsv data/inputs inputs/manifest.csv
ls -lh $HOME/af3_release_bundle_1316/repo.tgz
```

Expected: 144 lines in `sessions_release.txt` (the frozen sessions of the six labels) and about 241 in `sessions_outside.txt`
(the freeze's `summary.md` counts 241 bucket folders of these labels outside the lists); a `repo.tgz` of about 0.2 GB. Every
process of these labels ran on `data/inputs/` (seeds 1 to 5), so no other input folder is needed.

## A4. Laptop: create the VM (cloud resource; Lorenzo)

```
gcloud compute instances create af3-release-build --project=af2-tpu-benchmark --zone=europe-west4-a --machine-type=e2-standard-8 --image-family=debian-12 --image-project=debian-cloud --boot-disk-size=150GB --boot-disk-type=pd-balanced --scopes=storage-ro --max-run-duration=8h --instance-termination-action=DELETE
gcloud compute scp --project=af2-tpu-benchmark --zone=europe-west4-a $HOME/af3_release_bundle_1316/repo.tgz $HOME/af3_release_bundle_1316/sessions_release.txt $HOME/af3_release_bundle_1316/sessions_outside.txt af3-release-build:~/
gcloud compute ssh af3-release-build --project=af2-tpu-benchmark --zone=europe-west4-a --command='mkdir -p ~/repo && tar xzf ~/repo.tgz -C ~/repo && python3 --version && ls ~/repo'
```

Disk: the 144 sessions take 75.3 GB in the bucket (`*_data.json` 17.9 GB, full confidences 41.5 GB, the captures 6.8 GB,
copied but not packaged, dumps 1.3 GB), the outside sessions without outputs well under 1 GB, the archives about 7 GB, the bundle
0.2 GB: about 84 GB, so 150 GB leaves room. `--max-run-duration=8h` against about 2 h expected.

## A5. VM: copy, check, build and verify, detached

```
gcloud compute ssh af3-release-build --project=af2-tpu-benchmark --zone=europe-west4-a --command='BATCH=followups1316 nohup bash ~/repo/scripts/release/vm_steps.sh all > ~/vm_steps.log 2>&1 < /dev/null & disown; echo started'
gcloud compute ssh af3-release-build --project=af2-tpu-benchmark --zone=europe-west4-a --command='grep -E "start|done|FAILED|!!|verify|status|archives" ~/vm_steps.log | cut -c1-200; tail -2 ~/vm_steps.log | cut -c1-200; df -h ~ | tail -1'
```

| step | what | expected |
|---|---|---|
| copy | about 110,000 objects, 75 GB, within the region (the first build copied 324 GiB in 23 min) | about 10 min |
| check-inputs | 144 sessions, 3,374 processes (`fu13` 1,790, `fu14` 1,110, `rcx` 400, `hlo` 16, `memlimit_ah` 18, `warm_th` 40), about 18 GB of `*_data.json`; status pass | about 3 min |
| build | the 7 VM archives of the batch (`release.py archives --built_on vm --batch followups1316`), about 48 GB raw | about 1.5 h |
| verify | every member | about 15 min |
| | **total, without surprises** | **about 2 h** |

A refusal stops the build and removes what it wrote; the causes are those of step 6 of Part B, plus an XLA dump whose printed
constants exceed 65,536 characters or that holds an MLIR resource blob (look at it for the model weights before anything else).
The full confidences and the outside sessions' records exist only in the bucket, so they are scanned here for the first time.

## A6. Laptop: copy the archives back (internet egress: about 6.5 GiB)

```
mkdir -p $HOME/af3_release_1316/from_vm/R1 $HOME/af3_release_1316/from_vm/R2
gcloud compute scp --project=af2-tpu-benchmark --zone=europe-west4-a 'af3-release-build:~/release/R2/*.tar.gz' 'af3-release-build:~/release/R2/*.sha256' $HOME/af3_release_1316/R2/
gcloud compute scp --project=af2-tpu-benchmark --zone=europe-west4-a 'af3-release-build:~/release/R1/outside_freeze_records_followups1316.tar.gz*' $HOME/af3_release_1316/R1/
gcloud compute scp --project=af2-tpu-benchmark --zone=europe-west4-a 'af3-release-build:~/release/inputs_check.*' $HOME/af3_release_1316/from_vm/
gcloud compute scp --project=af2-tpu-benchmark --zone=europe-west4-a 'af3-release-build:~/release/R1/REDACTIONS.tsv' $HOME/af3_release_1316/from_vm/R1/
gcloud compute scp --project=af2-tpu-benchmark --zone=europe-west4-a 'af3-release-build:~/release/R2/REDACTIONS.tsv' $HOME/af3_release_1316/from_vm/R2/
gcloud compute ssh af3-release-build --project=af2-tpu-benchmark --zone=europe-west4-a --command='cd ~/release && sha256sum R2/*.tar.gz R2/*.sha256 R1/outside_freeze_records_followups1316.tar.gz*' > $HOME/af3_release_1316/vm_sha256.txt
gcloud compute instances delete af3-release-build --project=af2-tpu-benchmark --zone=europe-west4-a --quiet
gcloud compute instances list --project=af2-tpu-benchmark --filter='name=af3-release-build'
```

The VM's R2 folder holds only the 6 new archives (the laptop's R2 archives are not there), so the wildcard copies those. The
last command prints nothing once the VM is deleted (its disk goes with it). The upload goes through the web form from the laptop
(A9): with about 7 GB to send, the API form of Part B is not needed.

## A7. Laptop: the paper's supplement, then finish and verify the two records against the drafts

First compile the final supplement on branch `paper` (its worktree, `$HOME/Desktop/af3-paper`), after the last change to the
paper, and copy it with the fixed name of `release.py` (`SUPPLEMENT_NAME`) into a folder of its own:

```
make -C $HOME/Desktop/af3-paper/paper supplement.pdf
mkdir -p $HOME/af3_release_supplement
cp $HOME/Desktop/af3-paper/paper/supplement.pdf $HOME/af3_release_supplement/Pazienza_AlphaFold3_cross_platform_reproducibility_supplement.pdf
```

Then finish and verify the two records:

```
(cd $HOME/af3_release_1316 && shasum -a 256 -c vm_sha256.txt)
python3 scripts/release/release.py merge-redactions --out $HOME/af3_release_1316 --record R1 --from $HOME/af3_release_1316/from_vm/R1/REDACTIONS.tsv
python3 scripts/release/release.py merge-redactions --out $HOME/af3_release_1316 --record R2 --from $HOME/af3_release_1316/from_vm/R2/REDACTIONS.tsv
cp $HOME/af3_release_1316/from_vm/inputs_check.csv $HOME/af3_release_1316/R1/release_inputs_check_followups1316.csv
cp $HOME/af3_release_1316/from_vm/inputs_check.json $HOME/af3_release_1316/R1/release_inputs_check_followups1316.json
python3 scripts/release/release.py sums --out $HOME/af3_release_1316 --previous results/release/vm_build_20261109 --supplement $HOME/af3_release_supplement/Pazienza_AlphaFold3_cross_platform_reproducibility_supplement.pdf
python3 scripts/release/release.py verify --out $HOME/af3_release_1316 --previous results/release/vm_build_20261109
```

`sums --supplement` refuses a file with another name, one that does not start with `%PDF-` or one over 1 GiB. It reads the
PDF three ways: its raw bytes, its decoded streams (a PDF keeps its text compressed there) and the text `pdftotext` extracts.
Each may hold the contact address once and no other address; any other private data stops it. Without `pdftotext`, a warning
says that the text was checked in the streams only. Then it copies the PDF into R2, before `SHA256SUMS`. Without
`--supplement`, `sums` only warns that R2 has no supplement, unless the previous version holds it (a later version keeps it).

`sums --previous` keeps, in each record's `SHA256SUMS` and `REDACTIONS.tsv`, the files of the drafts that are not rebuilt here,
with their recorded SHA-256 and redaction rows; it stops if a record would pass 100 files or 50 GB, kept files included. It
writes `zenodo_changes_R1.csv` and `zenodo_changes_R2.csv` in `$HOME/af3_release_1316`: every file of each draft with its
action, keep, replace, add or delete, and its size. Expected: R1 43 files, R2 89 files with the supplement marked `add`, R2 about 44.6 GB; "verify: OK", with the kept
files counted as kept. In R1, `release_inputs_check.csv` and `.json` of the first build are kept (sessions of freeze `68923012`).
If an archive the laptop rebuilt is marked replace although nothing of it should have changed (the input and pipeline archives,
`session_records.tar.gz`, `session_records_followups.tar.gz`), stop and compare its `.sha256` manifest with the first build's
(`$HOME/af3_release/R1` and `R2` hold them) before uploading.

## A8. Laptop: keep the build records (the `--previous` of the next version)

```
mkdir -p results/release/build_20261117/R1 results/release/build_20261117/R2
cp $HOME/af3_release_1316/R1/SHA256SUMS $HOME/af3_release_1316/R1/REDACTIONS.tsv results/release/build_20261117/R1/
cp $HOME/af3_release_1316/R2/SHA256SUMS $HOME/af3_release_1316/R2/REDACTIONS.tsv results/release/build_20261117/R2/
cp $HOME/af3_release_1316/zenodo_files_*.json $HOME/af3_release_1316/zenodo_changes_*.csv $HOME/af3_release_1316/vm_sha256.txt results/release/build_20261117/
```

Use the date of the actual build in the folder name. `results/` is not committed; the row of section 10 names the folder.

## A9. Zenodo: update the two drafts in the web form (Lorenzo; nothing publishes)

For each record, open its draft at https://zenodo.org/uploads (the one with the reserved DOI) and follow its
`zenodo_changes_<record>.csv`:

1. **Files.** Delete every file marked `replace` or `delete` from the draft (the bin icon of the file row); then drag in every
   file marked `replace` or `add` from `$HOME/af3_release_1316/<record>/`, and wait until each shows as finished. Files marked
   `keep` stay as they are. Expected, if A7 marks the unchanged archives keep:
   - R1: replace `README.md`, `LICENCES.md`, `REDACTIONS.tsv`, `SHA256SUMS`, `freeze.tar.gz` and its `.sha256`,
     `session_lists_launch_records.tar.gz` and its `.sha256`, `release_release.py`, `release_RUNBOOK.md`, and the lists A1
     remade (`release_inventory.md`, `release_layout.md`, `release_layout.csv`, `release_summary.csv`, `release_sessions.csv`,
     `release_excluded_sessions.csv`, `release_excluded_files.csv`, `release_OUTSIDE_SESSIONS.csv`);
     add `session_records_followups1316.tar.gz`, `outside_freeze_records_followups1316.tar.gz` (each with its `.sha256`),
     `release_inputs_check_followups1316.csv` and `.json`, `code_alphafold-on-tpu_zenodo-v1.tar.gz` (with its `.sha256`);
     nothing to delete. 35 files become 43.
   - R2: replace `README.md`, `LICENCES.md`, `REDACTIONS.tsv`, `SHA256SUMS`, `analysis_outputs.tar.gz` and its `.sha256`; add
     the 6 new archives with their `.sha256` (12 files, about 6.9 GB) and `Pazienza_AlphaFold3_cross_platform_reproducibility_supplement.pdf`; nothing to delete.
     76 files become 89.
   The csv files are what counts: if they differ from this list, they say why (a rebuilt archive that differs).
2. **Description.** Replace it with the `description` of the record's `zenodo.json` (now 439 sessions and freeze `4ec185c5...`,
   follow-ups 1 to 16, and the OSF links). If R2's description is already in place, add only the last sentence of its "Paper"
   paragraph: "The paper's supplementary material is the PDF Pazienza_AlphaFold3_cross_platform_reproducibility_supplement.pdf in
   this record."
3. **Related works.** Add the eight OSF links of the record's `zenodo.json`, each with the relation "Is documented by" and the
   resource type "Other": https://osf.io/qtz3v, https://osf.io/fegsy, https://osf.io/nsbgp, https://osf.io/64bpy,
   https://osf.io/c4kh7, https://osf.io/eafkx, https://osf.io/h9yw8, https://osf.io/hcxm7. Add the keyword `pre-registration`.
4. **Check.** Compare the MD5 Zenodo shows for the new archives with `md5 -q FILE`, the large ones at least; the number of files
   (43 and 89) and the total size against A7's figures. For R2, check that the licence is still the custom "AlphaFold 3 Output
   Terms of Use" and no CC licence.
5. **Save** each draft. Publish by hand only when the preprint goes out (row of 2026-11-09: publication with the arXiv preprint,
   after the repository is made public).

The browser must stay open and the laptop awake (`caffeinate -dims` in a terminal) while the files upload.

## Expected cost of Part A (indicative list prices, as in Part B; check the current price pages before running)

| item | quantity | price | cost |
|---|---|---|---|
| e2-standard-8, europe-west4, on demand | about 2.5 h (8 h at most) | about 0.30 USD/h | about 0.75 USD (2.40 at most) |
| pd-balanced boot disk, 150 GB | about 2.5 h (8 h at most) | about 0.11 USD per GB-month | about 0.06 USD (0.18 at most) |
| bucket to VM, same region | about 76 GB | no charge | 0 |
| Cloud Storage reads (class B operations) and listings | about 111,000 objects, plus the laptop's listing of about 485,000 | 0.0004 USD per 1,000 | about 0.25 USD |
| internet egress, VM to laptop (A6) | about 6.5 GiB | about 0.12 USD/GiB | about 0.80 USD |
| **total** | | | **about 2 USD (4 at most)** |

# Part B. The full build (the first build, 2026-11-09; for a rebuild from scratch)

These are the steps of the first build, kept as they ran (row of 2026-11-09). A rebuild of everything from scratch follows them
with today's script: `build` then needs `--paper_ref` for `analysis_outputs.tar.gz` and `--code_ref` for the code copy, the bundle
needs `LICENSES` and the new freeze folder, and the counts and sizes are those of `layout` (R1 43 files, R2 89 files with the supplement, about 45 GB)
rather than those below. The first build was made from commit `366159b`, then tagged `zenodo-v1`; a rebuild would tag its own
commit, as Part A does.

## 0. Laptop: list the bucket and build the archives made locally

The listing only reads the bucket and creates nothing (a few minutes; about 400,000 objects).

```
gcloud storage ls -l -r 'gs://af2-tpu-benchmark-af3-results/af3/**' > results/release/inventory/bucket_listing.txt
python3 scripts/release/release.py inventory
python3 scripts/release/release.py layout
python3 scripts/release/release.py scan --root results/af3 --out $HOME/af3_release_scan
python3 scripts/release/release.py build --root results/af3 --out $HOME/af3_release --archives $(python3 scripts/release/release.py archives --built_on laptop)
python3 scripts/release/release.py verify --out $HOME/af3_release
```

Expected: `inventory` exits 0. If it exits 2, `unmapped_sessions.csv` lists sessions named like follow-ups 6 to 12 that no row of section
10 maps: stop, and either add the row's mapping to `OUTSIDE_RULES` in release.py or decide that the session stays out; do not
guess. `scan` takes about 10 minutes and exits 0, with the counts of the row of 2026-11-08 (no secret, no private address). `build` writes
7 R1 archives and 5 R2 archives (`inputs_official_pipeline.tar.gz`, the three `nas_*` and `analysis_outputs.tar.gz`), "verify: OK". These R2 archives need no check-inputs: they are made from the
repository, not from session folders. It took about 14 minutes on 2026-11-08 (with the two local partial archives) and needs about 2 GB free. A refusal stops the build and removes what it wrote: see step 6.

## 1. Laptop: the bundle the VM needs

The VM needs the release script, the freeze's session list and comparison (to classify sessions), the frozen inputs of every
follow-up (for check-inputs), their manifests, and the lists of sessions to copy. No weights, no outputs.

```
mkdir -p $HOME/af3_release_bundle
awk -F, 'NR > 1 && $2 != "outside" { print $1 }' results/release/inventory/sessions.csv > $HOME/af3_release_bundle/sessions_release.txt
awk -F, 'NR > 1 && $2 == "outside" { print $1 }' results/release/inventory/sessions.csv > $HOME/af3_release_bundle/sessions_outside.txt
COPYFILE_DISABLE=1 tar czf $HOME/af3_release_bundle/repo.tgz scripts/release results/freeze/followups612_20261108/sessions.tsv results/freeze/followups612_20261108/comparison.tsv data/inputs data/inputs_repl data/inputs_large data/inputs_official_data inputs/manifest.csv inputs/ppi/manifest.csv inputs/repl/manifest.csv inputs/large/manifest.csv inputs/official_data/manifest.csv
wc -l $HOME/af3_release_bundle/sessions_release.txt $HOME/af3_release_bundle/sessions_outside.txt
ls -lh $HOME/af3_release_bundle/repo.tgz
```

Expected: at most 832 lines in `sessions_release.txt` (288 frozen sessions, 15 superseded, up to 529 attempts) and at most 384 in
`sessions_outside.txt` (the counts of the estimate of 2026-11-08; launches that wrote nothing to the bucket, 43 of them, have no line);
a `repo.tgz` of about 1 GB (3.0 GB of frozen inputs with their MSAs and alignments, compressed).

## 2. Laptop: create the VM (cloud resource; Lorenzo)

```
gcloud compute instances create af3-release-build --project=af2-tpu-benchmark --zone=europe-west4-a --machine-type=e2-standard-8 --image-family=debian-12 --image-project=debian-cloud --boot-disk-size=500GB --boot-disk-type=pd-balanced --scopes=storage-ro --max-run-duration=16h --instance-termination-action=DELETE
```

`--scopes=storage-ro`: the VM can read the results bucket and write nowhere in Cloud Storage. With
`--instance-termination-action=DELETE`, Google deletes the VM after 16 hours even if the last step is forgotten.

Disk, from the bucket sizes in the final freeze: the released sessions take about 325 GiB (of which `*_data.json`, needed only by
the check, 101 GiB, and full confidences 186 GiB), the archives about 36 GiB and the bundle 3 GiB: about 365 GiB, or 392 GB. A 400 GB
disk would hold them with almost nothing to spare, so the disk is 500 GB; the difference costs about 0.15 USD.

Duration, an estimate from the rates measured on the laptop (gzip 27 MB/s, the privacy checks 34 MB/s on full confidences), taken
lower on the VM's slower vCPUs:

| step | what | expected |
|---|---|---|
| 4 | copy about 370,000 objects, 325 GiB, within the region | about 2 h |
| 5 | check-inputs: about 100 GiB of `*_data.json` | about 30 min |
| 6 | build: about 250 GB raw through the guard (about 2.5 h) and gzip (about 3.5 h), one archive after another | about 6 h |
| 6 | verify: every member of every archive | about 1 h |
|   | **total, without surprises** | **about 10 h** |

Hence `--max-run-duration=16h`. If the build is the bottleneck, the duration can be cut by running archives in parallel, but they would
have to be merged by hand (`REDACTIONS.tsv`, `SHA256SUMS`): not worth it for one run.

## 3. Laptop: copy the bundle to the VM

```
gcloud compute scp --project=af2-tpu-benchmark --zone=europe-west4-a $HOME/af3_release_bundle/repo.tgz $HOME/af3_release_bundle/sessions_release.txt $HOME/af3_release_bundle/sessions_outside.txt af3-release-build:~/
gcloud compute ssh af3-release-build --project=af2-tpu-benchmark --zone=europe-west4-a --command='mkdir -p ~/repo && tar xzf ~/repo.tgz -C ~/repo && python3 --version && ls ~/repo'
```

## 4 to 6. VM: copy, check, build and verify, detached

`scripts/release/vm_steps.sh` runs the three steps in order and stops at the first failure. It runs detached, so that a lost SSH
connection or a sleeping laptop does not stop it:

```
gcloud compute ssh af3-release-build --project=af2-tpu-benchmark --zone=europe-west4-a --command='nohup bash ~/repo/scripts/release/vm_steps.sh all > ~/vm_steps.log 2>&1 < /dev/null & disown; echo started'
gcloud compute ssh af3-release-build --project=af2-tpu-benchmark --zone=europe-west4-a --command='grep -E "start|done|FAILED|!!|verify|status" ~/vm_steps.log | cut -c1-200; tail -2 ~/vm_steps.log | cut -c1-200; df -h ~ | tail -1'
```

The second command shows the progress, and can be repeated. A failed step can be run again alone: `vm_steps.sh copy`, `check` or `build`.

**Step 4, copy** (same region: no egress). Sessions outside the freeze are copied without their AlphaFold3 outputs. Expected: no FAILED
line and as many folders as sessions in the two lists. A rerun copies only what is missing.

**Step 5, every `*_data.json` against its frozen input.** Expected: `"status": "pass"`, every process `same` except failed processes
(memory-limit sizes that ran out of memory) without a data JSON. Any `differs` stops the release: the build refuses to start, and
`~/release/inputs_check.csv` names the process and the field. What is compared: name and dialect; modelSeeds equal
to the process's seeds and among the input's, except that follow-up 8 (kind `seeds`) may use seeds 6 to 20, which its frozen inputs do
not list (`SEEDS_BEYOND_INPUT`; no other kind and no other seed); bondedAtomPairs and userCCD absent or empty in both; the same sequence
entries in the same order, each with every field equal (id, sequence, unpairedMsa, pairedMsa, templates, ccdCodes,
...), a field missing from the frozen input being allowed only as AlphaFold3's default (`modifications: []`); the
frozen input's SHA-256 equal to the one the run recorded. Not compared: AlphaFold3's dialect `version`. If the status
is `incomplete` (processes that exited 0 without a data JSON), stop and look before building.

**Step 6, build and verify.** Expected: 31 R2 archives (about 37 GB, the largest `af3_large_full_confidences.tar.gz` at about 9 GB), and
`attempt_superseded_records.tar.gz` and `outside_freeze_records.tar.gz` in R1, "verify: OK". With the 5 R2 archives from step 0, R2 has
36.

A refusal stops the build and removes what it wrote. It is one of: weights by name, size or SHA-256; a file over 1 GiB; a bucket other
than the results bucket named in a text file; an email address in a text file that is not on the redaction list; a WireGuard or ssh
key or an API token in a text file; a redaction that would change an AlphaFold3 output file; a superseded session without the official
weights; a session no row maps; or no passing check-inputs. The scan of 2026-11-08 covered every releasable file on the laptop (278,833
members). Files that exist only in the bucket (the full confidences, and the records of sessions outside the freeze with no local
folder) are scanned here for the first time, so a refusal is possible here and only here. If one is refused for an email address, stop,
look at it, and add it to `records/redact_email_paths.txt` only if the address is to be redacted, with a reason in `REDACT_REASONS`. If
one is refused for a secret, stop: revoke the secret, and only then decide what to do with the file.

## 7. The two ways on from here

Choose by how the records will be uploaded (last section), since each sends the R2 archives over the internet once:

- **Web interface, from the laptop:** do steps 7a and 8, then delete the VM (step 9), then upload.
- **Zenodo API, from the VM:** do step 7b and upload from the VM, then delete the VM. No copy of R2 comes back to the laptop.

### 7a. Laptop: copy the archives back (internet egress: about 35 GiB)

```
mkdir -p $HOME/af3_release/R1 $HOME/af3_release/R2 $HOME/af3_release/from_vm/R1 $HOME/af3_release/from_vm/R2
gcloud compute scp --project=af2-tpu-benchmark --zone=europe-west4-a 'af3-release-build:~/release/R2/*.tar*' 'af3-release-build:~/release/R2/*.sha256' $HOME/af3_release/R2/
gcloud compute scp --project=af2-tpu-benchmark --zone=europe-west4-a 'af3-release-build:~/release/R1/attempt_superseded_records.tar.gz*' 'af3-release-build:~/release/R1/outside_freeze_records.tar.gz*' $HOME/af3_release/R1/
gcloud compute scp --project=af2-tpu-benchmark --zone=europe-west4-a 'af3-release-build:~/release/inputs_check.*' $HOME/af3_release/from_vm/
gcloud compute scp --project=af2-tpu-benchmark --zone=europe-west4-a 'af3-release-build:~/release/R1/REDACTIONS.tsv' $HOME/af3_release/from_vm/R1/
gcloud compute scp --project=af2-tpu-benchmark --zone=europe-west4-a 'af3-release-build:~/release/R2/REDACTIONS.tsv' $HOME/af3_release/from_vm/R2/
gcloud compute ssh af3-release-build --project=af2-tpu-benchmark --zone=europe-west4-a --command='cd ~/release && sha256sum R2/*.tar* R2/*.sha256 R1/attempt_superseded_records.tar.gz* R1/outside_freeze_records.tar.gz*' > $HOME/af3_release/vm_sha256.txt
```

The last line records the SHA-256 the VM computed, to compare with the laptop's copies in step 8. The patterns are quoted so that zsh
does not expand them on the laptop. Both REDACTIONS.tsv files exist: every AlphaFold3 log on the VM has a home path replaced.

### 7b. VM: bring the laptop's archives to it (no egress: ingress is free)

```
gcloud compute ssh af3-release-build --project=af2-tpu-benchmark --zone=europe-west4-a --command='mkdir -p ~/repo_lists'
gcloud compute scp --project=af2-tpu-benchmark --zone=europe-west4-a $HOME/af3_release/R1/*.tar.gz $HOME/af3_release/R1/*.sha256 af3-release-build:~/release/R1/
gcloud compute scp --project=af2-tpu-benchmark --zone=europe-west4-a $HOME/af3_release/R2/inputs_official_pipeline.tar.gz* $HOME/af3_release/R2/nas_*.tar.gz* $HOME/af3_release/R2/analysis_outputs.tar.gz* af3-release-build:~/release/R2/
gcloud compute scp --project=af2-tpu-benchmark --zone=europe-west4-a $HOME/af3_release/R1/REDACTIONS.tsv af3-release-build:~/laptop_R1_REDACTIONS.tsv
gcloud compute scp --project=af2-tpu-benchmark --zone=europe-west4-a $HOME/af3_release/R2/REDACTIONS.tsv af3-release-build:~/laptop_R2_REDACTIONS.tsv
gcloud compute scp --project=af2-tpu-benchmark --zone=europe-west4-a results/release/layout.md results/release/layout.csv results/release/inventory/inventory.md results/release/inventory/summary.csv results/release/inventory/sessions.csv results/release/inventory/excluded_sessions.csv results/release/inventory/excluded_files.csv results/release/inventory/OUTSIDE_SESSIONS.csv af3-release-build:~/repo_lists/
gcloud compute ssh af3-release-build --project=af2-tpu-benchmark --zone=europe-west4-a --command='mkdir -p ~/repo/results/release/inventory && cd ~/repo_lists && mv layout.* ~/repo/results/release/ && mv * ~/repo/results/release/inventory/ && cd ~ && python3 repo/scripts/release/release.py merge-redactions --out release --record R1 --from laptop_R1_REDACTIONS.tsv && python3 repo/scripts/release/release.py merge-redactions --out release --record R2 --from laptop_R2_REDACTIONS.tsv && cp release/inputs_check.csv release/R1/release_inputs_check.csv && cp release/inputs_check.json release/R1/release_inputs_check.json && python3 repo/scripts/release/release.py sums --out release && python3 repo/scripts/release/release.py verify --out release && ls release/R1 | wc -l && ls release/R2 | wc -l'
```

Expected: "verify: OK", 35 files in R1 and 76 in R2 (at most 100 per record; `sums` stops if either
is over Zenodo's limits). Then go to the last section, API form.

## 8. Laptop: finish and verify the two records (after 7a)

```
(cd $HOME/af3_release && shasum -a 256 -c vm_sha256.txt)
python3 scripts/release/release.py merge-redactions --out $HOME/af3_release --record R1 --from $HOME/af3_release/from_vm/R1/REDACTIONS.tsv
python3 scripts/release/release.py merge-redactions --out $HOME/af3_release --record R2 --from $HOME/af3_release/from_vm/R2/REDACTIONS.tsv
cp $HOME/af3_release/from_vm/inputs_check.csv $HOME/af3_release/R1/release_inputs_check.csv
cp $HOME/af3_release/from_vm/inputs_check.json $HOME/af3_release/R1/release_inputs_check.json
python3 scripts/release/release.py sums --out $HOME/af3_release
python3 scripts/release/release.py verify --out $HOME/af3_release
ls $HOME/af3_release/R1 | wc -l
ls $HOME/af3_release/R2 | wc -l
```

Expected: every copied file "OK" against the VM's SHA-256; "verify: OK"; R1: 9 archives, 35 files; R2: 36 archives, 76 files (Zenodo:
at most 100 per record and 50 GB; `sums` stops otherwise). `sums` adds each record's README.md and LICENCES.md (from
`scripts/release/records/`) and, for R1, the release tooling and lists as `release_*` files (a Zenodo record has no folders), then writes
SHA256SUMS. `verify` reads all of R2 and takes about 30 minutes on the laptop.

## 9. Laptop: delete the VM (Lorenzo)

```
gcloud compute instances delete af3-release-build --project=af2-tpu-benchmark --zone=europe-west4-a --quiet
gcloud compute instances list --project=af2-tpu-benchmark --filter='name=af3-release-build'
```

Expected: the list prints nothing (the boot disk is deleted with the VM).

## Expected cost (indicative list prices; check the current price pages before running)

| item | quantity | price | cost |
|---|---|---|---|
| e2-standard-8, europe-west4, on demand | about 10 h (16 h at most: `--max-run-duration`) | about 0.30 USD/h | about 3.00 USD (4.80 at most) |
| pd-balanced boot disk, 500 GB | about 10 h (16 h at most) | about 0.11 USD per GB-month | about 0.75 USD (1.20 at most) |
| bucket to VM, same region | about 325 GiB | no charge | 0 |
| Cloud Storage reads (class B operations) and listings | about 370,000 objects | 0.0004 USD per 1,000 | about 0.15 USD |
| internet egress, once: VM to laptop (7a) or VM to Zenodo (API form) | about 35 GiB | about 0.12 USD/GiB | about 4.20 USD |
| **total** | | | **about 8 USD (10.50 at most)** |

For comparison, building everything on the laptop would download about 325 GiB, of which about 270 GiB are not already on the laptop (about 32
USD of egress). Sending the archives both to the laptop and from the VM to Zenodo would double the egress line, so do only one.

## Upload to Zenodo (Lorenzo; last, and nothing here publishes)

Both forms leave two drafts, with the DOIs reserved before step 0. Lorenzo checks each draft (files, sizes, metadata, licence, DOI, a
README that opens) and presses Publish by hand; a published record cannot be deleted. Zenodo's limits apply per record: 50 GB and 100
files, with no folders.

The arXiv preprint and the conference version are added later as related works ("is supplement to") in the Zenodo metadata of each
record, with no new version needed. The READMEs and `zenodo.json` already point there.

### Form 1: the web interface, from the laptop (after steps 7a, 8 and 9)

1. Open the draft of R1 at https://zenodo.org/uploads, the one with the reserved DOI.
2. Drag in every file of `$HOME/af3_release/R1` (35 files, about 0.5 GB), and wait until each shows as finished.
3. Fill in the form from `scripts/release/records/R1/zenodo.json` (title, creators and ORCID, description, keywords, licence, related
   identifiers, notes for the contact).
4. Save the draft. Do the same for R2 with `$HOME/af3_release/R2` (76 files, about 38 GB). **R2's licence is a custom one:** in the
   Licenses field remove the default licence the draft was saved with, choose "Add custom", title `AlphaFold 3 Output Terms of Use`,
   link `https://github.com/google-deepmind/alphafold3/blob/main/OUTPUT_TERMS_OF_USE.md` (the `rights` entry of R2's `zenodo.json`).
5. Compare the MD5 Zenodo shows for a few files with `md5 -q FILE`, the large ones at least.
6. Preview, check, and publish by hand, R1 first or R2 first as you prefer: each DOI already exists. **Before publishing R2, check that
   the preview shows the custom licence and no CC licence.** R2's outputs are not licensed CC BY or CC0.

The browser must stay open and the laptop awake (`caffeinate -dims` in a terminal). With a slow or metered link, R2 takes many hours and
the largest archive is the one most likely to fail: use the API form instead.

### Form 2: the Zenodo API, on the VM (after step 7b, before step 9)

Create the token on https://zenodo.org/account/settings/applications/ with the `deposit:write` scope only, so that it cannot publish
(publishing needs `deposit:actions`). Open an interactive shell on the VM, so that the token is not on any command line of the laptop:

```
gcloud compute ssh af3-release-build --project=af2-tpu-benchmark --zone=europe-west4-a
```

The rest runs in that shell. The token is typed at the prompt, not echoed, not in the shell's history and never written to a file; it
lives in this shell's memory until the shell exits.

```
read -rs ZENODO_TOKEN; echo "token read: ${#ZENODO_TOKEN} characters"
API=https://zenodo.org/api/deposit/depositions
R1_ID=24057470   # the end of the R1 draft's URL, the same number as its DOI: check
R2_ID=24057544   # the same for R2
upload() {  # upload ID FOLDER: every file of FOLDER into the draft ID
  bucket=$(curl -sS --fail -H "Authorization: Bearer $ZENODO_TOKEN" "$API/$1" | python3 -c 'import json,sys; print(json.load(sys.stdin)["links"]["bucket"])')
  for f in "$2"/*; do
    echo "== $f"
    curl -sS --fail --retry 3 --retry-delay 30 --retry-all-errors -o /dev/null -A 'alphafold-on-tpu-release' -H "Authorization: Bearer $ZENODO_TOKEN" --upload-file "$f" "$bucket/$(basename "$f")" || echo "FAILED $f"
  done
}
upload "$R1_ID" ~/release/R1 2>&1 | tee ~/upload_R1.log
upload "$R2_ID" ~/release/R2 2>&1 | tee ~/upload_R2.log
grep -c FAILED ~/upload_R1.log ~/upload_R2.log
```

Expected: 0 and 0. Uploading a file again replaces it, so a failed one can simply be sent again. If the connection may drop, run this inside `tmux` (`sudo apt-get install -y tmux`): typed into the `tmux` shell, the token stays in that shell only.

Check what arrived against the local files, by name, size and MD5:

```
check() {  # check ID FOLDER
  curl -sS --fail -H "Authorization: Bearer $ZENODO_TOKEN" "$API/$1/files" > ~/zenodo_files_$1.json
  python3 - "$2" ~/zenodo_files_$1.json <<'PY'
import hashlib, json, pathlib, sys
folder, listing = pathlib.Path(sys.argv[1]), json.load(open(sys.argv[2]))
remote = {f['filename']: f for f in listing}
local = {p.name: p for p in folder.iterdir() if p.is_file()}
print('files: local', len(local), 'remote', len(remote), 'missing', sorted(set(local) - set(remote)), 'extra', sorted(set(remote) - set(local)))
bad = 0
for name in sorted(set(local) & set(remote)):
  h = hashlib.md5()
  with open(local[name], 'rb') as f:
    while block := f.read(1 << 22):
      h.update(block)
  if h.hexdigest() != remote[name]['checksum'].replace('md5:', ''):
    print('DIFFERS', name)
    bad += 1
print('differing', bad)
PY
}
check "$R1_ID" ~/release/R1
check "$R2_ID" ~/release/R2
```

Expected: no file missing or extra, `differing 0`.

The metadata: **only R1 goes through this endpoint.** The deposit API takes only licence ids and, by its reference, defaults to `cc-zero`
for a dataset, with no field for a custom licence (developers.zenodo.org, read on 2026-11-08), so sending R2's metadata this way could
publish it under a licence the Terms do not allow. R2's metadata, licence included, is filled in by hand in the form, as in form 1, steps
3, 4 and 6. A `PUT` also replaces the whole metadata of the draft: `zenodo.json` has no affiliation or funding, so add them in the form
afterwards if the draft should carry them. R1, from its `zenodo.json`:

```
curl -sS --fail -o ~/put_R1.json -X PUT -H 'Content-Type: application/json' -H "Authorization: Bearer $ZENODO_TOKEN" --data @$HOME/repo/scripts/release/records/R1/zenodo.json "$API/$R1_ID"
python3 -c "import json,os; m=json.load(open(os.path.expanduser('~/put_R1.json')))['metadata']; print(m.get('license'), m.get('doi') or m.get('prereserve_doi'))"
unset ZENODO_TOKEN
exit
```

Expected: `curl` exits 0 (a 400
prints an error naming the field); the last line prints `cc-by-4.0` and `10.5281/zenodo.24057470`. If the DOI differs, stop. Then delete the
VM (step 9), revoke the token on the same Zenodo page, fill in R2's form (custom licence included) and check both drafts in the browser, and
publish by hand. The API form leaves no copy of R2 on the
laptop: keep a copy of `SHA256SUMS` of each record, which `results/release/` does not hold, by copying it from the draft.

# Part C. Later versions (new follow-ups after the arXiv preprint)

A later version adds the archives of its new labels and the updated READMEs, lists, manifests and freeze files, and keeps every
other archive of the previous version byte for byte: those are neither rebuilt nor uploaded again. The steps:

1. **Freeze extension.** Extend `scripts/freeze/make_freeze_manifest.py` with a new flag that implies the previous one (as
   `--followups1316` implies `--followups612`), run it as in the row of 2026-11-17, and commit the new freeze with its row of
   section 10. `results/freeze/INDEX.md` then names it as final.
2. **One entry per label in `release.py`.** Point `FREEZE` and `FREEZE_ID` at the new freeze; add a batch to `BATCHES` (for example
   `'followups17': {'freeze': ..., 'freeze_id': FREEZE_ID, 'sessions': N, 'what': ...}`) and set `CURRENT_BATCH` to it; add one
   entry to `LATER_LABELS` for each new label: its freeze kind, the plan prefixes of its session names, the batch, its R2 archive
   (one per follow-up, structures, full confidences and logs; a further archive only for data of another kind, as the XLA dumps
   of follow-up 16) and the rules that map each of its sessions outside the freeze to its row of section 10. Nothing else in the
   script changes: the archives, the R1 records of the batch (`session_records_<batch>.tar.gz`,
   `outside_freeze_records_<batch>.tar.gz`), the classification and the VM lists follow from the entry. Run the tests: the archives
   of the earlier batches keep their members (`test_first_build_archives_keep_their_members_without_the_new_kinds`); add the
   new labels to the parametrised tests. Add a row for each new archive to the README of its record, and update the session count
   and freeze identifier in both READMEs and both `zenodo.json`.
3. **Laptop part**, as steps A1 to A3 of Part A, with the new tag, `--code_ref` and `--paper_ref` naming it, and `--batch` the new
   batch. Set `CODE_TAG` in `release.py` to the new tag: the new code copy is a new archive (add) and the old one is deleted from
   the new version (`zenodo_changes_R1.csv` says so).
4. **VM part**, as steps A4 to A6 with `BATCH=` the new batch: only the new sessions are copied and only the new archives built.
5. **Finish**, as step A7, with `--previous` the folder where the build records of the version before were kept (A8 says which:
   for the version after this one, `results/release/build_20261117/`, or the date of the actual build).
6. **Zenodo.** If the records are still drafts, change the draft's files as `zenodo_changes_R1.csv` and `zenodo_changes_R2.csv`
   say (Part A, A10). If they are published, press "New version" on each record: Zenodo starts the new version with every file of
   the previous one; then delete, replace and add the files as the two lists say, edit the description, and publish by hand. A new
   version gets its own DOI; the concept DOI of each record stays and always resolves to the latest version.

Limits: R2 holds about 44.6 GB and 89 files after this release (step A7 prints the exact figures), so a later version can add
at most about 5 GB and 11 files to it. A follow-up larger than that needs a third record: add `R3` to `RECORDS`, `PLAIN_FILES` and
`ZENODO_IDS`, set the record of its archives to `'R3'` in its `LATER_LABELS` entry, and reserve a DOI for it first.

# Part D. Version 2 of the records (2026-11-30): the code at tag zenodo-v2, three new analyses, no supplement

Version 1 of both records was published on 2026-11-25 (R1 49 files, R2 93 files). Its build records are in
`results/release/build_20261125/`: the `SHA256SUMS` and `REDACTIONS.tsv` of each record and Zenodo's listing of each
record after the upload (`zenodo_files_now_<id>.json`, which `release.py` reads as the listing of the previous version).
That folder is the `--previous` of this version. Version 2 goes with version 2 of the arXiv preprint
(arXiv:2611.34462v2). No session is added. So there is no new batch, no check-inputs and no VM: every archive of this
version is built on the laptop. The inventory and the layout are made again after the tag (D3), from a read-only listing
of the bucket, because `sums` copies them into R1 as `release_*` files and the layout names the code archive.

What changes against version 1:

- R1: `code_alphafold-on-tpu_zenodo-v2.tar.gz` and its manifest are added (the commit tagged `zenodo-v2`).
  `code_alphafold-on-tpu_zenodo-v1.tar.gz` and its manifest are deleted from this version and stay in version 1.
  `README.md`, `LICENCES.md`, `release_release.py`, `release_RUNBOOK.md`, `release_layout.md`, `release_layout.csv` and
  `SHA256SUMS` are replaced. The other `release_*` lists stay the same if the bucket holds no new session (D3).
- R2: `analysis_outputs.tar.gz` and its manifest are replaced. The new archive adds the three analyses made after version 1
  (`results/analysis/fu03_a6_20261127/`, `mainout_20261127/` and `ties11_20261127/`) and takes `paper/assets/` from the
  commit tagged `zenodo-v2`, whose `paper/assets/` is the same as that of commit `627086a` of branch `paper` (version 2 of
  the preprint). The paper's supplement, `Pazienza_AlphaFold3_cross_platform_reproducibility_supplement.pdf`, is deleted
  (decision of 2026-11-27): the supplementary material is appended to the paper on arXiv. `DROPPED_FILES` in `release.py`
  makes `sums --previous` mark it delete and stops `sums` if it is back in a record folder. `README.md`, `LICENCES.md`,
  `REDACTIONS.tsv` and `SHA256SUMS` are replaced.
- Every other archive is the file of version 1, byte for byte. `sums --previous` marks it keep, and it is not uploaded
  again. The archives that only the VM can build are not built at all: their SHA-256 come from version 1.

## D1. Laptop, before the tag: build every local archive and compare it with version 1

```
mkdir -p results/release/build_20261130
python3 scripts/release/release.py build --root results/af3 --out results/release/build_20261130 --archives inputs_targets_manifests.tar.gz,inputs_repl_large.tar.gz,msa_provenance.tar.gz,freeze.tar.gz,session_lists_launch_records.tar.gz,session_records.tar.gz,session_records_followups.tar.gz,inputs_official_pipeline.tar.gz,nas_naspaz8-af3_run1.tar.gz,nas_naspaz6-af3_run1.tar.gz,nas_naspaz8-af3_run2.tar.gz,analysis_outputs.tar.gz,session_records_followups1316.tar.gz,session_records_followups1721.tar.gz --paper_ref HEAD --code_ref none
python3 scripts/release/release.py sums --out results/release/build_20261130 --previous results/release/build_20261125
python3 scripts/release/release.py verify --out results/release/build_20261130 --previous results/release/build_20261125
```

Expected (as run on 2026-11-30): about 13 minutes and about 1.5 GB. The 13 archives other than `analysis_outputs.tar.gz`
have the SHA-256 of version 1, archive and manifest, and `sums` marks them keep. `analysis_outputs.tar.gz` gains the 22
files of the three new analyses and the new `paper/assets/` (1,479 members against 1,443), and no member is removed. Without
the code archive, `sums` lists R1 with 47 files. If an archive other than `analysis_outputs.tar.gz` is marked replace, stop
and compare its `.sha256` manifest with version 1's before going on. `--paper_ref HEAD` here is a dry run: D4 rebuilds
`analysis_outputs.tar.gz` at the tag.

## D2. Commit, merge and tag (Lorenzo)

Commit the branch in its worktree, merge it into `main` in the main checkout with a fast-forward, and tag the merged
commit there. The tag stays local until D4 has passed: if the build refuses a file of the commit, a new commit and a moved
local tag fix it, and nothing public changes. Every later step runs in the main checkout.

```
git -C $HOME/Desktop/af3-zenodo-v2 add CITATION.cff README.md notes/analysis_plan.md scripts/release
git -C $HOME/Desktop/af3-zenodo-v2 commit -F $HOME/Desktop/af3_drafts/zenodo_v2_20261130/COMMIT_ZENODO_V2.txt
cd $HOME/Desktop/alphafold-on-tpu
git merge --ff-only zenodo-v2
git tag -a zenodo-v2 -m "Zenodo release, version 2 of the records, arXiv v2"
```

## D3. Laptop: keep version 1's lists, list the bucket, inventory and layout

The listing only reads the bucket (a few minutes, about 600,000 objects). Nothing is written to the bucket.

```
mkdir -p results/release/lists_zenodo_v1
cp -Rp results/release/inventory results/release/layout.md results/release/layout.csv results/release/lists_zenodo_v1/
gcloud storage ls -l -r 'gs://af2-tpu-benchmark-af3-results/af3/**' > results/release/inventory/bucket_listing.txt
python3 scripts/release/release.py inventory
python3 scripts/release/release.py layout
diff results/release/lists_zenodo_v1/inventory/sessions.csv results/release/inventory/sessions.csv
diff results/release/lists_zenodo_v1/layout.csv results/release/layout.csv
```

Expected: `inventory` exits 0 and `sessions.csv` is the same as in version 1 (no session was launched after the listing
of 2026-11-25). `layout` reports R1 with 14 archives and 49 files, and R2 with 44 archives and 92 files. In `layout.csv`
two rows change: the code archive (`code_alphafold-on-tpu_zenodo-v2.tar.gz`, the files of the tagged commit, 1,181 in the
dry run) and `analysis_outputs.tar.gz` (1,020 files against 998, the three new analyses). `layout.md` also changes in R2's
count, 92 files against 93, since the supplement is no longer a plain file of R2. If `inventory` exits 2 or `sessions.csv`
changes, stop and find out why before D4. If the bucket holds objects written after 2026-11-25 in released sessions
(appended logs, for example), `inventory.md` and `summary.csv` change too, and `sums` then marks `release_inventory.md`
and `release_summary.csv` replace: look at the difference before uploading them.

## D4. Laptop: rebuild the two archives that name the tag, then finish and verify

```
python3 scripts/release/release.py build --root results/af3 --out results/release/build_20261130 --archives analysis_outputs.tar.gz,code_alphafold-on-tpu_zenodo-v2.tar.gz --code_ref zenodo-v2 --paper_ref zenodo-v2
python3 scripts/release/release.py sums --out results/release/build_20261130 --previous results/release/build_20261125
python3 scripts/release/release.py verify --out results/release/build_20261130 --previous results/release/build_20261125
git rev-parse 'zenodo-v2^{commit}'
tar xzf results/release/build_20261130/R1/code_alphafold-on-tpu_zenodo-v2.tar.gz -O CODE_COMMIT.txt | head -1
```

`PAPER_ASSETS_COMMIT.txt` in `analysis_outputs.tar.gz` and `CODE_COMMIT.txt` in the code copy name the tag and its commit,
so both archives are rebuilt after the tag, and `sums` writes the two `zenodo_changes_<record>.csv` again (with the
SHA-256 and the MD5 of every file). Expected: `verify: OK`, with the line that the code copy holds the same files as the
tagged commit, and the last two commands print the same hash. R1: 49 files, keep 40, replace 7 (`README.md`,
`LICENCES.md`, `release_release.py`, `release_RUNBOOK.md`, `release_layout.md`, `release_layout.csv` and `SHA256SUMS`),
add 2 and delete 2 (the code archives of `zenodo-v2` and `zenodo-v1`, with their manifests). R2: 92 files, keep 86,
replace 6 (`README.md`, `LICENCES.md`, `REDACTIONS.tsv`, `SHA256SUMS`, `analysis_outputs.tar.gz` and its manifest) and
delete 1 (the supplement).

## D5. Push (Lorenzo)

```
git push origin main
git push origin zenodo-v2
git push archive main zenodo-v2
```

## D6. Zenodo: a new version of each record in the web form (Lorenzo)

On each published record, press "New version". Zenodo starts the new version with every file of version 1. Then follow
`results/release/build_20261130/zenodo_changes_<record>.csv`: delete each file marked `replace` or `delete`, upload each
file marked `replace` or `add` from `results/release/build_20261130/<record>/`, and leave each file marked `keep`. Fill in
the description, the version, the publication date and the related works, compare the MD5 Zenodo shows with the `md5`
column, check R2's custom licence, and publish by hand. A new version gets its own DOI, and the DOI of all versions of
each record stays the same.

## D7. Keep the build records

`results/release/build_20261130/` holds both `SHA256SUMS`, both `REDACTIONS.tsv`, `zenodo_files_<id>.json` and
`zenodo_changes_<record>.csv`. It is the `--previous` of a later version. `results/` is not committed.
`results/release/lists_zenodo_v1/` keeps the lists of version 1.

# Part E. Version 3 of the records: follow-ups 22 to 28, a new freeze and the code at tag zenodo-v3

Version 2 of both records was published on 2026-12-01 (R1 49 files, R2 92 files and 46.43 GB). Its build records are in
`results/release/build_20261130/`, the `--previous` of this version. Version 3 goes with version 3 of the arXiv preprint.
It adds follow-ups 22 to 28 (labels `tdt`, `feh`, `trf`, `rch`, `rcc`, `rco` and `pyv`, batch `followups2228` in
`release.py`). These need a new freeze, a check of their inputs against the `*_data.json` in the bucket, and archives
that only a VM can build. So this version runs as Part A did, with a VM, and finishes as Part D did, with `--previous`.

What changes against version 2:

- R1. `freeze.tar.gz` (the new freeze folder) and `session_lists_launch_records.tar.gz` (the lists and launch records
  since 2026-11-25) are rebuilt and replaced, each with its manifest. `session_records_followups2228.tar.gz` (laptop),
  `outside_freeze_records_followups2228.tar.gz` (VM), `code_alphafold-on-tpu_zenodo-v3.tar.gz` (laptop, each with its
  manifest) and `release_inputs_check_followups2228.csv` and `.json` are added. `code_alphafold-on-tpu_zenodo-v2.tar.gz`
  and its manifest are deleted from this version and stay in version 2. `README.md`, `LICENCES.md`, `REDACTIONS.tsv`,
  `SHA256SUMS` and the `release_*` files that change are replaced.
- R2. `af3_fu22_28.tar.gz` (VM) is added: the structures, summary confidences, ranking scores, terms and logs of
  follow-ups 22 to 28, and the feature arrays of follow-up 23. Their full confidences and `*_data.json` stay out
  (`FU2228_LEFT_OUT` in `release.py`). `analysis_outputs.tar.gz` is rebuilt with the analyses of follow-ups 22 to 28 and
  `paper/assets/` of the tag. `hlo_xla_dumps.tar.gz` is rebuilt on the VM from the same 2 sessions, so that
  `NOTICE_XLA_DUMPS.txt` carries the licence statement that `LICENCES.md` has given since version 2. Its dump files keep
  their SHA-256 (E9 checks it). `README.md`, `LICENCES.md`, `REDACTIONS.tsv` and `SHA256SUMS` are replaced.
- Every other archive is the file of version 2, byte for byte. `sums --previous` marks it keep, and it is not uploaded
  again.

Expected: R1 55 files, R2 94 files. R2 grows to about 48.4 GB: version 2's 46.43 GB, about 1.3 GB of structures, ranking
files and logs, about 0.6 GB of feature arrays, and part B of follow-up 22. `sums` stops a record above 50 GB or 100 files.

The record texts (`records/R1/README.md`, `records/R2/README.md`, both `zenodo.json`) and the repository's `README.md`
name the new freeze by names that start with FREEZE_V3 until E2 fills them in. `sums` refuses a plain file that still
holds one (`PLACEHOLDER` in `release.py`).

## E0. Before the freeze

Part B of follow-up 22 is complete and recorded on `main`, with its completion row and its sessions in
`scripts/analysis_runs/tdt/sessions.txt`. The branch `freeze-v3` (worktree `$HOME/Desktop/af3-freeze-v3`) takes those
commits. Then the `tdt` entry of `LATER_LABELS` in `release.py` gets the rule of part B (`tdt_atd_`, with its row), and
`NOT_FROZEN_2228` in `scripts/freeze/make_freeze_manifest.py` lists every local session folder of part B that no list
holds, with its row. The local dry run and the tests then pass:

```
git -C $HOME/Desktop/af3-freeze-v3 merge main
cd $HOME/Desktop/af3-freeze-v3
analysis/.venv/bin/python scripts/freeze/make_freeze_manifest.py --local_only --followups2228 --out $HOME/Desktop/af3_drafts/freeze_zenodo_v3_fu22_28/dryrun_local_partb
analysis/figures/.venv/bin/python -m pytest -q -p no:cacheprovider analysis/tests scripts/release
```

Expected: the dry run lists the 607 sessions of freeze `d706dffc` and those of the seven lists, and its summary names
every local folder of these labels outside the lists with its row. `test_later_mapping_covers_the_local_launcher_records`
finds no unmapped launcher record.

## E1. Laptop: the freeze (read-only on the bucket)

In the worktree, with `DATE` the day of the run (for example `DATE=20261211`):

```
cd $HOME/Desktop/af3-freeze-v3
DATE=YYYYMMDD bash scripts/freeze/reproduce_followups2228.sh 2>&1 | tee $HOME/Desktop/af3_drafts/freeze_zenodo_v3_fu22_28/freeze_out.txt
```

The script refuses a folder that exists. Expected: the summary of `results/freeze/followups2228_YYYYMMDD/` lists the 607
sessions of `d706dffc` first, unchanged, then those of follow-ups 22 to 28, with no missing folder and no CRC32C mismatch
left unexplained. `results/freeze/INDEX.md` names it as the final freeze.

## E2. Laptop: fill in the freeze, test, commit (Lorenzo commits)

```
python3 $HOME/Desktop/af3_drafts/freeze_zenodo_v3_fu22_28/applica_freeze_v3.py --freeze results/freeze/followups2228_YYYYMMDD
python3 $HOME/Desktop/af3_drafts/freeze_zenodo_v3_fu22_28/applica_freeze_v3.py --freeze results/freeze/followups2228_YYYYMMDD --write
analysis/figures/.venv/bin/python -m pytest -q -p no:cacheprovider analysis/tests scripts/release
```

The script checks that the SHA-256 of `manifest_sha256.tsv` is the identifier of `summary.md` and that `sessions.tsv`
starts with the 607 sessions of `d706dffc`. Then it fills in the record texts and the repository's `README.md`, and
points `FREEZE`, `FREEZE_ID` and the batch `followups2228` of `release.py` at the new freeze. It writes nothing if a check
fails. The tests then run with the guard on: no record text may still name the freeze by FREEZE_V3. Then the freeze row of
section 10 goes into `notes/analysis_plan.md`, and the branch is committed in its worktree.

## E3. Merge, paper assets and tag (Lorenzo)

`paper/assets/` of version 3 of the preprint must be on `main` before the tag (the paper branch merged), since the tag
gives both the code copy and `paper/assets/`. If `main` moved after E0 (the paper branch merged, for example), merge it
into `freeze-v3` again in the worktree and rerun the tests of E2 before the merge below. The tag stays local until E9 has
passed.

```
cd $HOME/Desktop/alphafold-on-tpu
git merge --ff-only freeze-v3
git tag -a zenodo-v3 -m "Zenodo release, version 3 of the records, arXiv v3"
git rev-parse 'zenodo-v3^{commit}'
```

Every later step runs in the main checkout.

## E4. Laptop: keep version 2's lists, list the bucket, inventory, layout, scan

The listing only reads the bucket. Nothing is written to the bucket.

```
mkdir -p results/release/lists_zenodo_v2
cp -Rp results/release/inventory results/release/layout.md results/release/layout.csv results/release/lists_zenodo_v2/
gcloud storage ls -l -r 'gs://af2-tpu-benchmark-af3-results/af3/**' > results/release/inventory/bucket_listing.txt
python3 scripts/release/release.py inventory
python3 scripts/release/release.py layout
python3 scripts/release/release.py scan --root results/af3 --out $HOME/af3_release_v3_scan --archives freeze.tar.gz,session_lists_launch_records.tar.gz,analysis_outputs.tar.gz,session_records_followups2228.tar.gz,af3_fu22_28.tar.gz
```

Expected: `inventory` exits 0, with the sessions of the seven labels and of kind `outside_followups2228` added to
`sessions.csv` and no unmapped session. If it exits 2, `unmapped_sessions.csv` lists the sessions: stop, and map each to
its row in `LATER_LABELS` before going on. `layout` reports R1 with 16 archives and 55 files and R2 with 45 archives and
94 files. `scan` exits 0, with home paths and the account address in wrapper logs only.

## E5. Laptop: build the archives made locally

```
python3 scripts/release/release.py build --root results/af3 --out results/release/build_v3 --archives freeze.tar.gz,session_lists_launch_records.tar.gz,analysis_outputs.tar.gz,session_records_followups2228.tar.gz,code_alphafold-on-tpu_zenodo-v3.tar.gz --code_ref zenodo-v3 --paper_ref zenodo-v3
python3 scripts/release/release.py verify --out results/release/build_v3
tar xzf results/release/build_v3/R1/code_alphafold-on-tpu_zenodo-v3.tar.gz -O CODE_COMMIT.txt | head -1
```

Expected: 4 R1 archives and 1 R2 archive, "verify: OK", and the last command prints the hash of E3. A file of the tagged
commit that the guard refuses stops the build: fix it in a new commit and move the local tag before going on.

## E6. Laptop: the bundle the VM needs

```
mkdir -p $HOME/af3_release_bundle_v3/hlo
python3 scripts/release/release.py vm-lists --batch followups2228 --out $HOME/af3_release_bundle_v3
awk -F'\t' '$2 == "hlo" {print $1}' results/freeze/followups1721_20261125/sessions.tsv > $HOME/af3_release_bundle_v3/hlo/sessions_release.txt
: > $HOME/af3_release_bundle_v3/hlo/sessions_outside.txt
COPYFILE_DISABLE=1 tar czf $HOME/af3_release_bundle_v3/repo.tgz scripts/release LICENSES results/freeze/followups2228_YYYYMMDD/sessions.tsv results/freeze/followups2228_YYYYMMDD/comparison.tsv data/inputs data/inputs_official_data inputs/manifest.csv
wc -l $HOME/af3_release_bundle_v3/sessions_release.txt $HOME/af3_release_bundle_v3/sessions_outside.txt $HOME/af3_release_bundle_v3/hlo/sessions_release.txt
```

Expected: `sessions_release.txt` lists the sessions of the seven labels in the freeze, `sessions_outside.txt` their
sessions outside it, and `hlo/sessions_release.txt` the 2 sessions of follow-up 16. Follow-up 27 ran on
`data/inputs_official_data/`, and every other process on `data/inputs/`, so the bundle holds both.

## E7. VM: create, copy, check, build, detached (cloud resource, Lorenzo)

```
gcloud compute instances create af3-release-build --project=af2-tpu-benchmark --zone=europe-west4-a --machine-type=e2-standard-8 --image-family=debian-12 --image-project=debian-cloud --boot-disk-size=150GB --boot-disk-type=pd-balanced --scopes=storage-ro --max-run-duration=8h --instance-termination-action=DELETE
gcloud compute ssh af3-release-build --project=af2-tpu-benchmark --zone=europe-west4-a --command='mkdir -p ~/repo ~/hlo'
gcloud compute scp --project=af2-tpu-benchmark --zone=europe-west4-a $HOME/af3_release_bundle_v3/repo.tgz $HOME/af3_release_bundle_v3/sessions_release.txt $HOME/af3_release_bundle_v3/sessions_outside.txt af3-release-build:~/
gcloud compute scp --project=af2-tpu-benchmark --zone=europe-west4-a $HOME/af3_release_bundle_v3/hlo/sessions_release.txt $HOME/af3_release_bundle_v3/hlo/sessions_outside.txt af3-release-build:~/hlo/
gcloud compute ssh af3-release-build --project=af2-tpu-benchmark --zone=europe-west4-a --command='tar xzf ~/repo.tgz -C ~/repo && python3 --version && ls ~/repo'
gcloud compute ssh af3-release-build --project=af2-tpu-benchmark --zone=europe-west4-a --command='BATCH=followups2228 nohup bash ~/repo/scripts/release/vm_steps.sh all > ~/vm_steps.log 2>&1 < /dev/null & disown; echo started'
gcloud compute ssh af3-release-build --project=af2-tpu-benchmark --zone=europe-west4-a --command='grep -E "start|done|FAILED|!!|verify|status|archives" ~/vm_steps.log | cut -c1-200; tail -2 ~/vm_steps.log | cut -c1-200; df -h ~ | tail -1'
```

When `~/vm_steps.log` ends with "build: done", the second build makes the XLA dumps apart, in its own root and output
folder, with its own check of the inputs:

```
gcloud compute ssh af3-release-build --project=af2-tpu-benchmark --zone=europe-west4-a --command='ROOT=$HOME/bucket_hlo/af3 OUT=$HOME/release_hlo LISTS=$HOME/hlo ARCHIVES=hlo_xla_dumps.tar.gz nohup bash ~/repo/scripts/release/vm_steps.sh all > ~/vm_steps_hlo.log 2>&1 < /dev/null & disown; echo started'
gcloud compute ssh af3-release-build --project=af2-tpu-benchmark --zone=europe-west4-a --command='grep -E "start|done|FAILED|!!|verify|status|archives" ~/vm_steps_hlo.log | cut -c1-200; tail -2 ~/vm_steps_hlo.log | cut -c1-200'
```

Disk: the bucket copies of the sessions of follow-ups 22 to 28 take about 10 times their local light copy (6.2 GB before
part B), so about 65 GB with part B. The 2 sessions of follow-up 16 take 1.8 GB. 150 GB leaves room. Expected: check-inputs
"pass" in both logs, then the 2 archives of the batch and `hlo_xla_dumps.tar.gz`, and "verify: OK" twice.

## E8. Laptop: copy back, delete the VM (Lorenzo), check the dumps

```
mkdir -p results/release/build_v3/from_vm/R1 results/release/build_v3/from_vm/R2 results/release/build_v3/from_vm_hlo/R2
gcloud compute scp --project=af2-tpu-benchmark --zone=europe-west4-a 'af3-release-build:~/release/R2/af3_fu22_28.tar.gz*' results/release/build_v3/R2/
gcloud compute scp --project=af2-tpu-benchmark --zone=europe-west4-a 'af3-release-build:~/release/R1/outside_freeze_records_followups2228.tar.gz*' results/release/build_v3/R1/
gcloud compute scp --project=af2-tpu-benchmark --zone=europe-west4-a 'af3-release-build:~/release_hlo/R2/hlo_xla_dumps.tar.gz*' results/release/build_v3/R2/
gcloud compute scp --project=af2-tpu-benchmark --zone=europe-west4-a 'af3-release-build:~/release/inputs_check.*' results/release/build_v3/from_vm/
gcloud compute scp --project=af2-tpu-benchmark --zone=europe-west4-a 'af3-release-build:~/release/R1/REDACTIONS.tsv' results/release/build_v3/from_vm/R1/
gcloud compute scp --project=af2-tpu-benchmark --zone=europe-west4-a 'af3-release-build:~/release/R2/REDACTIONS.tsv' results/release/build_v3/from_vm/R2/
gcloud compute scp --project=af2-tpu-benchmark --zone=europe-west4-a 'af3-release-build:~/release_hlo/R2/REDACTIONS.tsv' 'af3-release-build:~/release_hlo/inputs_check.*' results/release/build_v3/from_vm_hlo/R2/
gcloud compute ssh af3-release-build --project=af2-tpu-benchmark --zone=europe-west4-a --command='sha256sum release/R2/af3_fu22_28.tar.gz* release/R1/outside_freeze_records_followups2228.tar.gz* release_hlo/R2/hlo_xla_dumps.tar.gz*' > results/release/build_v3/vm_sha256.txt
gcloud compute instances delete af3-release-build --project=af2-tpu-benchmark --zone=europe-west4-a --quiet
gcloud compute instances list --project=af2-tpu-benchmark --filter='name=af3-release-build'
```

Then check the copies and the dumps. The manifest of version 2's `hlo_xla_dumps.tar.gz` is kept from the build of version 1
(`$HOME/af3_release_1316/R2/`, the same file Zenodo holds, as `SHA256SUMS` of version 2 shows):

```
sed -e 's|release_hlo/R2/|R2/|' -e 's|release/R|R|' results/release/build_v3/vm_sha256.txt > results/release/build_v3/vm_sha256_local.txt
(cd results/release/build_v3 && shasum -a 256 -c vm_sha256_local.txt)
grep "hlo_xla_dumps.tar.gz.sha256" results/release/build_20261130/R2/SHA256SUMS
shasum -a 256 $HOME/af3_release_1316/R2/hlo_xla_dumps.tar.gz.sha256
diff $HOME/af3_release_1316/R2/hlo_xla_dumps.tar.gz.sha256 results/release/build_v3/R2/hlo_xla_dumps.tar.gz.sha256
```

Expected: every copy OK, the two SHA-256 of the old manifest agree, and `diff` shows one changed line, the one of
`NOTICE_XLA_DUMPS.txt`. Any other line stops the release: a dump file changed.

## E9. Laptop: finish and verify the two records against version 2

```
python3 scripts/release/release.py merge-redactions --out results/release/build_v3 --record R1 --from results/release/build_v3/from_vm/R1/REDACTIONS.tsv
python3 scripts/release/release.py merge-redactions --out results/release/build_v3 --record R2 --from results/release/build_v3/from_vm/R2/REDACTIONS.tsv
python3 scripts/release/release.py merge-redactions --out results/release/build_v3 --record R2 --from results/release/build_v3/from_vm_hlo/R2/REDACTIONS.tsv
cp results/release/build_v3/from_vm/inputs_check.csv results/release/build_v3/R1/release_inputs_check_followups2228.csv
cp results/release/build_v3/from_vm/inputs_check.json results/release/build_v3/R1/release_inputs_check_followups2228.json
python3 scripts/release/release.py sums --out results/release/build_v3 --previous results/release/build_20261130
python3 scripts/release/release.py verify --out results/release/build_v3 --previous results/release/build_20261130
```

Expected: "verify: OK". R1: 55 files, with `freeze.tar.gz`, `session_lists_launch_records.tar.gz` (each with its
manifest), `README.md`, `LICENCES.md`, `REDACTIONS.tsv`, `SHA256SUMS` and the `release_*` files that E4 changed marked
replace, the 2 archives of the batch and the code archive of `zenodo-v3` (each with its manifest) and the 2 check files
marked add, the code archive of `zenodo-v2` and its manifest marked delete, and the rest keep. R2: 94 files, with
`analysis_outputs.tar.gz` and `hlo_xla_dumps.tar.gz` (each with its manifest), `README.md`, `LICENCES.md`,
`REDACTIONS.tsv` and `SHA256SUMS` marked replace, `af3_fu22_28.tar.gz` and its manifest marked add, and the rest keep. If
any other archive is marked replace, stop and compare its manifest with version 2's before going on. The check of the
inputs of the 2 sessions of follow-up 16 stays in `from_vm_hlo/` and is not a file of the records: those sessions are
already in `release_inputs_check_followups1316.csv`.

## E10. Push (Lorenzo)

```
git push origin main
git push origin zenodo-v3
git push archive main zenodo-v3
```

## E11. Zenodo: a new version of each record in the web form (Lorenzo)

On each published record, press "New version". Zenodo starts the new version with every file of version 2. Follow
`results/release/build_v3/zenodo_changes_<record>.csv`: delete each file marked `replace` or `delete`, upload each file
marked `replace` or `add` from `results/release/build_v3/<record>/`, and leave each file marked `keep`. Fill in the
description and the version from the record's `zenodo.json`, add the related works `https://osf.io/tnk2x` and
`https://osf.io/qud2y` ("Is documented by", resource type "Other"), and leave the publication date to the day of
publication. Compare the MD5 Zenodo shows with the `md5` column, check R2's custom licence, and publish by hand. A new
version gets its own DOI, and the DOI of all versions of each record stays the same. To cite the new DOIs in the paper
before publishing, reserve them first. In the form of each new version, under "Digital Object Identifier", answer "No" to
"Do you already have a DOI for this upload?", press "Get a DOI now!", and save the draft. The reserved DOI is the one the
version keeps when it is published.

## E12. Keep the build records

`results/release/build_v3/` holds both `SHA256SUMS`, both `REDACTIONS.tsv`, `zenodo_files_<id>.json`,
`zenodo_changes_<record>.csv` and `vm_sha256.txt`. It is the `--previous` of a later version. `results/` is not committed.
`results/release/lists_zenodo_v2/` keeps the lists of version 2.
