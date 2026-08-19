# vastai-exp

Hands-off llama.cpp benchmarking on rented vast.ai GPUs. Pick a GPU, point at a
GGUF on Hugging Face, get tokens/sec back — no manual SSH, no leftover instances.

## Setup

You need Python 3.10+ (the [`vastai`](https://pypi.org/project/vastai/) package
requires `>=3.10,<4`), an SSH key pair, and a funded vast.ai account.

### 1. Virtual environment

```bash
git clone https://github.com/changtimwu/vastai-exp.git
cd vastai-exp

python3 -m venv venv
source venv/bin/activate          # Windows PowerShell: venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The venv has to live at `./venv` inside the repo: `bench.py` invokes
`venv/bin/vastai` by absolute path rather than trusting `$PATH`, so `./bench.py`
works whether or not the venv is activated. If you keep environments elsewhere,
symlink it — `ln -s ~/envs/vastai-exp venv`.

Deactivate with `deactivate`; wipe and start over with `rm -rf venv`.

### 2. Credentials

```bash
vastai set api-key <KEY>          # from https://cloud.vast.ai/manage-keys/
```

The key is written to `~/.config/vastai/vast_api_key`, outside the repo — it is
account-wide, not per-project, so this is a one-time step per machine.

### 3. SSH key

`bench.py` SSHes into the rented box, so vast.ai needs your public key. Generate
one if you don't have it (`ssh-keygen -t ed25519`), then register it:

```bash
vastai create ssh-key "$(cat ~/.ssh/id_ed25519.pub)"   # any local key works
```

### 4. Verify

```bash
vastai show user --raw | head          # 200 + your account JSON = key is good
vastai show ssh-keys                   # your key should be listed
./bench.py --help
```

If `./bench.py` dies with `No such file or directory: .../venv/bin/vastai`, the
venv is missing or was created somewhere other than `./venv` — redo step 1.

## Usage

```bash
./bench.py <hf-url> --gpu <type> --num-gpus <N> [--bin BIN] [--params "..."]
```

Example — Qwen3.6-27B with MTP speculative decoding on 2x RTX 5060 Ti:

```bash
./bench.py https://huggingface.co/unsloth/Qwen3.6-27B-MTP-GGUF \
    --gpu rtx-5060ti --num-gpus 2 \
    --bin llama-completion \
    --params "--spec-draft-p-min 0.75 --spec-type draft-mtp" \
    --max-hourly 0.4 --yes
```

Picking the right binary is a maze:

- `llama-completion` is the cleanest one-shot binary but its arg parser
  (`LLAMA_EXAMPLE_COMPLETION`) doesn't accept the speculative-decoding flags
  (`--spec-type`, `--spec-draft-p-min`, etc. are registered for
  `LLAMA_EXAMPLE_CLI`/`SERVER`/`SPECULATIVE` only). Use it for vanilla runs.
- `llama-cli` accepts the spec flags but enters chat REPL after `-p` finishes
  and loops on EOF. We rely on the `timeout 600` in `remote_setup.sh` and parse
  the `[ Prompt: X t/s | Generation: Y t/s ]` line that prints before the loop.
- `llama-bench` is purpose-built for benchmarking but has no speculation
  support at all.

What it does, end to end:

1. Searches vast.ai offers for the requested GPU/count, ordered by DLP/$.
2. Rents the top one (capped by `--max-hourly`).
3. SSHes in once the instance is running.
4. Builds latest llama.cpp from master with CUDA on the box.
5. `hf_hub_download`s a GGUF matching `--quant` (default `Q4_K_M`).
6. Runs `<bin> -m model -ngl 999 --tensor-split 1,1,... <params>`.
7. Pulls back `results/<id>.log` and `results/<id>.out`.
8. Destroys the instance — even on failure (in `finally`).

## Flags

| flag | default | notes |
|------|---------|-------|
| `--gpu` | required | e.g. `rtx-5060ti`, `rtx-4090`, `h100` (see `GPU_ALIASES` in `bench.py`) |
| `--num-gpus` | `1` | |
| `--bin` | `llama-bench` | use `llama-cli` for speculation flags |
| `--params` | `""` | passed verbatim to the binary |
| `--quant` | `Q4_K_M` | substring match against GGUF filenames |
| `--disk` | `120` GB | bump for Q6+ on a 30B+ model |
| `--image` | `nvidia/cuda:12.8.0-cudnn-devel-ubuntu22.04` | Blackwell-capable |
| `--max-hourly` | unset | reject offers above this $/hr |
| `--yes` | off | skip the rent-confirm prompt |
| `--keep` | off | leave the instance running after the run |

## Layout

```
bench.py           orchestrator: search → rent → run → tear down
remote_setup.sh    runs on the rented box: build llama.cpp, fetch GGUF, bench
requirements.txt   local deps — just the vastai CLI (see Setup)
venv/              vastai CLI + its deps (gitignored)
results/           per-instance .log and .out from each run (gitignored)
benchmarks/        committed writeups of past runs
```
