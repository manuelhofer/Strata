# Qwen4-35B-A3B on one Intel Arc A770 16 GB: the complete build

This branch is Strata **v0.2.44** plus everything one Arc A770 PC runs with Qwen4-35B-A3B `UD-Q4_K_XL`: the source changes, the
build script, the small tools for the two token lists and the full run configuration. Follow the steps in order and you get the
same engine with the same settings.

It is a personal project, not an official Strata release. The changes were made and measured on **one** PC. See [Limits](#limits)
before you use it on another card.

## What it does here

Same PC, same questions, measured within a few hours. "Unchanged" is v0.2.44 built from the release sources. The branch was built
and prepared exactly as described below. Its values are the mean of two runs on an otherwise idle PC.

| | v0.2.44 unchanged | this branch |
| --- | ---: | ---: |
| Writing German text | 38 tok/s | **104 tok/s** |
| Reading a technical drawing, answer as JSON | 46 tok/s | **144 tok/s** |
| Prompt of 53,875 tokens | 50 s | 44 s |
| Experts that fit into VRAM (of 10,240) | 4,182 | 4,601 |
| Correct fields on five drawings | 34 of 39 | 34 and 35 of 39 |

Agreement with llama.cpp on the same model file, 7,992 text positions (token ban list off, because llama.cpp has none):

| | Same most likely token | KL divergence | Perplexity (llama.cpp: 6.3783) |
| --- | ---: | ---: | ---: |
| v0.2.44 unchanged | 92.48 % | 0.0304 | 6.3908 |
| this branch | 92.34 % | 0.0315 | 6.3665 |

The test texts and drawings are not included. The differences between the two rows of the accuracy table are within the noise of
the test. Repeated runs and slightly different VRAM splits gave 92.3 to 92.8 %. The model file, the 8-bit context memory and the
rule that the full model checks every token are unchanged. Answers are not bit-identical to the unchanged engine: several sums are
added in another order.

The unchanged run used `--spec 4 --spec-min-p 0.5 --pcie-frac 0.8 --adapt-swaps 192 --vram-reserve-mib 1450`, the Q8_0 draft layer
and `STRATA_A770_Q4K=1`, `STRATA_A770_GR16=1`, `STRATA_VERIFY_STEPPED=1`, `STRATA_VERIFY_DEVICE_PLAN=1`. So the table compares two
complete setups. Part of the gain comes from settings and a smaller draft layer, not only from the new kernels.

## The test PC

Arc A770 16 GB, Ryzen 9 7900X (12 cores), 32 GB RAM (the server takes about 20 GB), NVMe disk, Linux 7.4 with the `xe` driver,
intel-compute-runtime 26.44.40734.8, intel-graphics-compiler 2.44.5, level-zero-loader 1.34.0, oneAPI 2026.1. Resizable BAR on.
Windows is untested.

Before you start:

- The card's driver works for your user: `ls /dev/dri` shows a `renderD128` and you are in the `render` group (`sudo usermod -aG
  docker,render $USER`, then log in again). More in [INTEL_ARC.md](INTEL_ARC.md#what-you-need).
- `git`, Python 3.10 or newer with `venv`, and Docker that runs without `sudo` (or oneAPI 2026.1 installed on the PC).
- glibc 2.38 or newer (`ldd --version`): Ubuntu 24.04, Debian 13, current Fedora or Arch. On an older system the programs from the
  container do not start; build natively there.

You need about 100 GB of free disk space: 39 GB of downloads, about 25 GB of prepared files, 13 GB for the build container.

## 1. Get the sources

```sh
git clone --branch a770-qwen4-0.2.44 https://github.com/manuelhofer/Strata.git
cd Strata
python3 -m venv terminal/.venv
terminal/.venv/bin/pip install -r terminal/requirements.txt
```

To see or port the changes only: `git diff 464a7bd a770-qwen4-0.2.44` (464a7bd is Strata v0.2.44).

## 2. Build

In a container, so the PC needs no oneAPI:

```sh
docker build --pull -t strata-sycl-dev engine/sycl/tools          # once, about 13 GB
docker run --rm -u "$(id -u):$(id -g)" -v "$PWD:$PWD" -w "$PWD" strata-sycl-dev \
    "source /opt/intel/oneapi/setvars.sh >/dev/null; a770/build.sh"
```

Or with oneAPI 2026.1 on the PC: `source /opt/intel/oneapi/setvars.sh && a770/build.sh`.

This writes `build-a770/strata` (the engine), `build-a770-vision/bin/strata-vision-sycl` (the picture reader) and `build-a770/lib`
(the oneAPI libraries both need, so they run outside the container). The first line it prints must name compiler 2026.1: the
container starts from a community image whose tag moves, and other versions are untested (measured here: 2026.1.0.20260617). Two
compile jobs need up to 7 GB of RAM; the whole build took 7 minutes here. The PC itself needs only the graphics driver packages
listed above.

## 3. Get and prepare the model

From `unsloth/Qwen4-35B-A3B-GGUF` on Hugging Face: `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (24.7 GB),
`UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` (11.5 GB), `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (2.0 GB) and, for pictures,
`mmproj-BF16.gguf` (0.9 GB). `M` is the folder for these files, `D` the folder for the prepared ones; the later steps use both.

```sh
M=/path/to/models; D=/path/to/strata-data; mkdir -p "$M" "$D"
terminal/.venv/bin/pip install -U huggingface_hub
terminal/.venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF --local-dir "$M" \
    UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
    MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf mmproj-BF16.gguf

PY=terminal/.venv/bin/python
$PY terminal/tools/qwen4_split_gguf.py --gguf $M/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --out $D/trunk40.gguf
$PY terminal/tools/iq_pack.py --gguf $D/trunk40.gguf --out $D/pack-UD-Q4_K_XL --compat-bf16
$PY terminal/tools/mtp_qwen4_rt.py --gguf $M/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --out $D/mtp-iq4nl \
    --experts iq4_nl --strip-unused-embd
$PY terminal/tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out $D/expert-profile.bin
```

The third command stores the draft layer's experts in 4 bits (432 instead of 816 MB), which leaves room for more experts of the
real model. The draft layer only proposes tokens; the full model decides. The last command writes a neutral order in which experts
are loaded into VRAM first; `--adapt-swaps` then adapts it while the server runs.

## 4. The two token lists

**Draft vocabulary** (which tokens the draft layer may propose; a missing one costs a little speed, never a wrong answer).
`--words` takes a dictionary of your language, for example from the `hunspell` packages; add your own text files to fit it better:

```sh
$PY a770/make_draft_vocab.py --gguf $M/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
    --words /usr/share/hunspell/de_DE.dic --out $D/draft_vocab.bin
```

**Token ban list** (optional). It bans every token in Cyrillic, Arabic, Hebrew, Indic and East Asian scripts, so stray foreign
characters cannot appear and 42 % of the output layer need not be computed. **Leave it out if you want answers in one of those
scripts**: delete `STRATA_TOKEN_BAN` and `STRATA_A770_BAN_SKIP` from the configuration.

```sh
$PY a770/make_token_ban.py --gguf $M/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --out $D/token-ban.bin
```

## 5. Configuration

Copy `a770/run-config.example.json` and replace every `/path/to/…` (`models` is `$M`, `strata-data` is `$D`). Create the folders
for `TMPDIR`, `NEO_CACHE_DIR` and `SYCL_CACHE_DIR` on a disk, not in RAM. Then adjust these to your PC:

- `STRATA_A770_SIDE_LP` and `STRATA_A770_SIDE_ADAPT` are CPU numbers for helper threads. `13-23` are the second threads of the
  7900X's cores. `lscpu -e` shows yours; choose CPUs the start line "pool workers on logical processors …" does not name. Only one
  range is accepted; if the free CPUs are not one block, delete both lines. `vision.threads` is the picture reader's thread count.
- `--vram-reserve-mib 950` assumes that nothing else needs much VRAM. With a desktop and a browser on the same card use 1450 or
  more.
- With an Intel graphics unit in the processor add `"ZE_AFFINITY_MASK": "0"` (or the A770's number from `sycl-ls`) to `env`.
  Untested here.
- Optional: `"--expert-profile-save", "/path/to/my-profile.bin"` in `args` lets the engine learn an expert order from your own
  use; name that file in `--expert-profile` later. One such profile gave no gain here, because swapping already reaches 91 to 94 %
  hits.

Without pictures delete the `vision` block.

## 6. Start and check

```sh
terminal/.venv/bin/python terminal/strata.py serve --profile my-config.json --host 127.0.0.1 --port 8080
```

The first start compiles the GPU code and takes several minutes; later starts use the cache. Then:

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"qwen4-35b-a3b","temperature":0,"max_tokens":200,"messages":[{"role":"user","content":"Explain in five sentences how a lathe works."}]}'
```

The log should show the hand-written kernels ("A770 hand-written down rows on"), the number of banned tokens and about 4,600
expert slots. With `STRATA_DECODE_TIMING=1` in `env` it also prints one line per request that shows where the time went.

## The switches

The `STRATA_A770_…` switches are off unless set; the example configuration sets the ones below. [SETTINGS.md](SETTINGS.md) lists
them with their value types; some of Strata's own switches are only in `terminal/data/settings-register.json`. Per-switch gains
are not listed: only the sum was measured on v0.2.44.

| Switch | Effect | Needs |
| --- | --- | --- |
| `STRATA_A770_Q4K=1`, `STRATA_A770_GR16=1` | Already in v0.2.44: 16-lane kernels. `GR16` now covers more of them | |
| `STRATA_A770_GU_ESIMD=1`, `STRATA_A770_DOWN_ESIMD=1` | Hand-written expert kernels that read the weights in contiguous blocks | `Q4K` |
| `STRATA_A770_GU_TOK_PACK=1` | Prepares the expert input once per token instead of once per expert | `GU_ESIMD` |
| `STRATA_A770_SWIGLU_DOWN_PACK=1` | Saves one pass between the two expert halves | `DOWN_ESIMD` |
| `STRATA_A770_IQ4NL_ESIMD=1` | The same for the 4-bit draft layer | |
| `STRATA_A770_GDN16=1`, `STRATA_A770_GDN_Q8=1`, `STRATA_A770_BATCH_COMMIT=1`, `STRATA_A770_QSA_Q8=1` | Battlemage's faster state and attention steps, enabled for Alchemist | `GDN_Q8` needs `GDN16` |
| `STRATA_GR_FUSED=1`, `STRATA_VERIFY_QDEDUP=1`, `STRATA_FUSE_HEAD_GR=1`, `STRATA_MTP_SHARED_BRANCH=0`, `STRATA_ATTN_MERGE_ACTIVE=1` | Strata's own switches (`MTP_SHARED_BRANCH` is on by default, the example turns it off); `GR_FUSED` and `ATTN_MERGE_ACTIVE` now also serve 9 to 16 tokens at once | **`GR_FUSED` needs `IGC_TotalGRFNum=256`**, see below |
| `STRATA_VERIFY_STEPPED=1`, `STRATA_A770_STEPPED_LEAN=1` | Submits the work layer by layer and leaves out waits that are then redundant | `--pcie-frac 0`, `STRATA_VERIFY_DEVICE_PLAN=0`, `STRATA_VERIFY_NO_HOST=0`; otherwise `LEAN` does nothing |
| `STRATA_A770_Q6H=2` | Output layer kernel that fits into the registers | |
| `STRATA_TOKEN_BAN=file`, `STRATA_A770_BAN_SKIP=2` | Token ban list; `BAN_SKIP=2` computes the allowed tokens only, and 9 to 16 text positions in one pass | planar Q6_K output layer (default) |
| `STRATA_A770_SPEC_CAP=12` | Up to 12 tokens checked at once, if the text repeats an earlier passage | build with `STRATA_WINDOW_MAX_T` 16 or more, `--spec 12 --mtp-max-t 8` |
| `STRATA_A770_SAM_SKIP_MTP=12`, `STRATA_A770_SAM_SKIP_STREAK=5`, `STRATA_A770_SAM_SKIP_MIN_K=4` | Skips the draft layer while the answer copies an earlier passage of at least 12 tokens | one GPU |
| `STRATA_SUFFIX_V2`, `STRATA_SUFFIX_V3`, `STRATA_R9700_Q4_SAM`, `STRATA_DRAFT_COPY` `=1` | Strata's own search for repeated passages | |
| `STRATA_A770_DRAFT_TAU=0.7`, `STRATA_A770_DRAFT_KEEP=0.4` | Stops drafting when the whole chain has become unlikely. `--spec-min-p` then has no effect | `KEEP` needs `TAU` |
| `STRATA_A770_PIPE_P=0.92`, `STRATA_A770_MTP_FAST_TOP=1`, `STRATA_A770_Q4_DHEAD=1` | Faster draft steps, smaller draft output layer | `Q4_DHEAD` needs `--mtp-draft-vocab` |
| `STRATA_A770_MIRROR_KEEP=1` | An expert that leaves VRAM stays in RAM instead of being read from disk again | |
| `STRATA_VIT_SM=2`, `STRATA_VIT_SCORES=128` | Faster picture reader (`terminal/tools/vision/own/vit_sycl.cpp`) | |
| `IGC_TotalGRFNum=256` | Compiler setting: 256 registers for every engine kernel. `a770/vision.sh` removes it for the picture reader, which is slower with it | |

**Do not set `STRATA_GR_FUSED=1` without `IGC_TotalGRFNum=256`.** The example configuration sets both. On an unchanged Strata
v0.2.46, `GR_FUSED` alone gave less accurate results on this card: 90.5 to 91.2 % the same most likely token as llama.cpp and KL
0.053 to 0.063, instead of 93.1 % and 0.030 with both. If you leave the register setting out, set `STRATA_GR_FUSED=0`. From
v0.2.45 on Strata turns `GR_FUSED` on by itself on Alchemist, so leaving it unset is not enough there. Details are in
[#11647](https://github.com/Niko1221/Strata/issues/11647#issuecomment-8232935603).

`STRATA_PROMPT_CACHE_ROOT_SKIP=N` is not in the example. It helps programs that send the same long system prompt again and again
when the chat template puts a short turn before it.

## Changes that act without a switch

These also reach other Intel cards. Except for the Q4_0 change they give the same results by reading the code; **they were only
run on an A770**. The named switches are older than this branch and also turn off related v0.2.44 defaults, so for an exact
comparison build v0.2.44 itself.

- Several 8-bit outputs are written as 32-bit words instead of single bytes: the 8-bit context memory (`STRATA_KV_WIDE_HOST=0`
  goes back to bytes), the input conversion of the expert and dense layers, and the state step.
- The search for the best attention blocks uses a parallel sum instead of one thread (`STRATA_QSA_TOPK_SCAN=0` goes back for very
  long contexts), and several barriers cover local memory only.
- Dense Q4_0 matrices use the wide kernel (`STRATA_MMVQ_WIDE_32=0` goes back). This changes rounding.
- Q8_0 matrices take 9 to 16 tokens in one pass.
- On Alchemist the wide dense kernels use 256 registers from 4 tokens on (`STRATA_MMVQ_LARGE_GRF=0` goes back).
- The draft layer waits until its token list has reached the GPU. Before, the memory could be released too early.
- Log-probabilities are computed with AVX2 when the CPU has it.
- The draft layer no longer copies unconfirmed steps to RAM.

## Tried and left off

Slower or no gain on this card: the matrix units (XMX) in the small windows of text generation (`STRATA_A770_Q8_XMX`,
`STRATA_A770_Q6_XMX`), tree drafting (`STRATA_A770_TREE`), always submitting ahead (`STRATA_A770_DRAFT_PIPE`), uncached weight
loads (`STRATA_A770_DOWN_STREAM`), `--spec 16`, the Q4_0 draft layer (`--mtp-q4`). The code is included and off. Other
`STRATA_A770_…` names in the source are experiments or diagnostics; leave them unset.

## Limits

- One card, one model file, one CPU, Linux. Other Alchemist cards should work but are untested, Battlemage is untested, and so are
  two GPUs.
- Do not copy the `STRATA_A770_…` switches to a Battlemage card. Some check the card, others do not.
- The hand-written expert kernels fit Qwen4-35B-A3B only (2048 wide, 512 per expert, 8 experts per token). Other models use the
  old ones.
- Speed depends on the text. Repetitive output (code edits, JSON) is much faster than new prose.
- The kernels and this text were written with AI help (Claude and Gemini) and tested on the PC above. Reviews and results from
  other cards are welcome.
