#!/usr/bin/env python3
"""
Hands-off llama.cpp benchmarking on rented vast.ai GPUs.

Example:
    ./bench.py https://huggingface.co/unsloth/Qwen3.6-27B-MTP-GGUF \\
        --gpu rtx-5060ti --num-gpus 2 \\
        --bin llama-cli \\
        --params "--spec-draft-p-min 0.75 --spec-type draft-mtp"

Prerequisites:
    - vastai API key set:  vastai set api-key <KEY>
    - SSH key registered:  vastai create ssh-key "$(cat ~/.ssh/id_ed25519.pub)"
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VASTAI = ROOT / "venv" / "bin" / "vastai"
REMOTE_SETUP = ROOT / "remote_setup.sh"

# user-friendly aliases -> vast.ai's gpu_name field (spaces become _)
GPU_ALIASES = {
    "rtx-5060ti": "RTX_5060_Ti",
    "rtx-5070ti": "RTX_5070_Ti",
    "rtx-5080": "RTX_5080",
    "rtx-5090": "RTX_5090",
    "rtx-4090": "RTX_4090",
    "rtx-4080": "RTX_4080",
    "rtx-3090": "RTX_3090",
    "rtx-3060": "RTX_3060",
    "h100": "H100_SXM",
    "h100-pcie": "H100_PCIE",
    "a100": "A100_SXM4",
}


def vastai(*args: str) -> str:
    out = subprocess.run([str(VASTAI), *args], check=True, capture_output=True, text=True)
    return out.stdout


def normalize_gpu(name: str) -> str:
    key = name.lower().replace("_", "-").replace(" ", "-")
    return GPU_ALIASES.get(key, name.replace("-", "_").replace(" ", "_"))


def search_offers(gpu: str, num_gpus: int, min_disk_gb: int,
                  min_cpu_ram_gb: int, max_hourly: float | None) -> list[dict]:
    # NOTE: vastai's `cpu_ram` filter expects GB (the JSON field is MB) —
    # don't mix units here.
    parts = [
        f"gpu_name={gpu}",
        f"num_gpus={num_gpus}",
        # vastai applies `verified=true` by default unless we pass `-n` below.
        # That over-filters during low-supply windows (many hosts show
        # `verified=None` — self-test pending — but are perfectly rentable).
        # We drop the default and re-add `external=false` so we still avoid
        # cloud-proxy offers; the reliability filter is the quality gate.
        "external=false",
        "rentable=true",
        f"disk_space>={min_disk_gb}",
        f"cpu_ram>={min_cpu_ram_gb}",
        "reliability>0.98",
        # vastai's `cuda_max_good` filter only matches on certain snap points
        # (e.g. >=12.8 works, >=12.7/12.4/12.0 all return 0). Use 12.8 so our
        # CUDA 12.8 image actually runs — without this filter we land on hosts
        # whose NVIDIA driver is too old and the binary falls back to CPU-only.
        "cuda_max_good>=12.8",
        "inet_down>=200",
    ]
    if max_hourly is not None:
        parts.append(f"dph_total<={max_hourly}")
    raw = vastai("search", "offers", " ".join(parts),
                 "-n", "-o", "dlperf_per_dphtotal-", "--raw")
    return json.loads(raw)


def attach_ssh_key(instance_id: int, pubkey_path: Path) -> None:
    pubkey = pubkey_path.read_text().strip()
    vastai("attach", "ssh", str(instance_id), pubkey)


def create_instance(offer_id: int, image: str, disk_gb: int, onstart_cmd: str) -> int | None:
    """Try to create an instance from offer_id. Return None if the offer was
    snapped up in between search and create (`no_such_ask`); raise on other errors."""
    try:
        raw = vastai(
            "create", "instance", str(offer_id),
            "--image", image,
            "--disk", str(disk_gb),
            "--ssh",
            "--direct",
            "--onstart-cmd", onstart_cmd,
            "--cancel-unavail",
            "--raw",
        )
    except subprocess.CalledProcessError as e:
        raw = (e.stdout or "") + (e.stderr or "")
    try:
        resp = json.loads(raw)
    except json.JSONDecodeError:
        if "no_such_ask" in raw or "not available" in raw:
            return None
        raise RuntimeError(f"create returned non-JSON: {raw[:300]}")
    if not resp.get("success", True):
        if "no_such_ask" in str(resp).lower():
            return None
        raise RuntimeError(f"create failed: {resp}")
    return resp["new_contract"]


def show_instance(instance_id: int) -> dict:
    raw = vastai("show", "instance", str(instance_id), "--raw")
    return json.loads(raw)


_SSH_URL_RE = re.compile(r"ssh://(?P<user>[^@]+)@(?P<host>[^:]+):(?P<port>\d+)")


def wait_ssh(instance_id: int, timeout: int = 480) -> dict:
    """Wait for the instance to be running and reachable via its direct ssh-url.

    The ssh3.vast.ai proxy endpoint (info['ssh_host']) often refuses our key even
    after attach; the direct endpoint from `vastai ssh-url` works reliably.
    """
    deadline = time.monotonic() + timeout
    last_status = None
    while time.monotonic() < deadline:
        info = show_instance(instance_id)
        status = info.get("actual_status")
        if status != last_status:
            print(f"  status: {status}")
            last_status = status
        if status == "running":
            url = vastai("ssh-url", str(instance_id)).strip()
            m = _SSH_URL_RE.match(url)
            if m and _ssh_ping(m.group("host"), int(m.group("port"))):
                info["_ssh_host"] = m.group("host")
                info["_ssh_port"] = int(m.group("port"))
                return info
        time.sleep(10)
    raise TimeoutError(f"instance {instance_id} not SSH-ready within {timeout}s")


def _ssh_ping(host: str, port: int) -> bool:
    try:
        r = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
             "-o", "ConnectTimeout=5", "-o", "UserKnownHostsFile=/dev/null",
             "-p", str(port), f"root@{host}", "true"],
            capture_output=True, timeout=10,
        )
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def destroy_instance(instance_id: int) -> None:
    # -y is load-bearing: `vastai destroy instance` prompts for confirmation and
    # exits *0* when the prompt is aborted on EOF (which is what happens with no
    # tty, e.g. capture_output=True or a backgrounded run). Without it check=True
    # sees success, we print "destroyed", and the instance bills forever.
    try:
        vastai("destroy", "instance", str(instance_id), "-y")
    except subprocess.CalledProcessError as e:
        print(f"WARN: destroy failed for {instance_id}: {e.stderr or e}", file=sys.stderr)
        return
    # Don't trust the CLI's word for it either -- confirm it left the list.
    for _ in range(6):
        time.sleep(5)
        try:
            live = {i["id"] for i in json.loads(vastai("show", "instances", "--raw") or "[]")}
        except (subprocess.CalledProcessError, json.JSONDecodeError, TypeError):
            continue
        if instance_id not in live:
            print(f"  destroyed {instance_id}")
            return
    print(f"WARN: {instance_id} still listed after destroy -- CHECK MANUALLY, "
          f"it is still billing", file=sys.stderr)


def ssh_run(info: dict, remote_cmd: str) -> int:
    cmd = [
        "ssh", "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-p", str(info["_ssh_port"]), f"root@{info['_ssh_host']}",
        remote_cmd,
    ]
    return subprocess.run(cmd).returncode


def scp(info: dict, src: str, dst: str, direction: str = "to") -> None:
    host = info["_ssh_host"]
    port = info["_ssh_port"]
    base = ["scp", "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null", "-P", str(port)]
    if direction == "to":
        subprocess.run(base + [src, f"root@{host}:{dst}"], check=True)
    else:
        subprocess.run(base + [f"root@{host}:{src}", dst], check=True)


def parse_hf_url(url: str) -> str:
    m = re.match(r"https?://huggingface\.co/([^/?#]+/[^/?#]+)", url)
    if not m:
        raise ValueError(f"not a Hugging Face model URL: {url}")
    return m.group(1)


_TIMING_RE = re.compile(r"\[\s*Prompt:\s*([\d.]+)\s*t/s\s*\|\s*Generation:\s*([\d.]+)\s*t/s\s*\]")
_BUILD_RE = re.compile(r"^build\s*:\s*(\S+)", re.MULTILINE)


def write_summary(args, repo_id: str, gpu: str, pick: dict,
                  instance_id: int, out_path: Path) -> Path | None:
    """Parse the benchmark stdout and write a curated markdown summary."""
    try:
        text = out_path.read_text(errors="replace")
    except FileNotFoundError:
        return None
    timing = _TIMING_RE.search(text)
    build = _BUILD_RE.search(text)

    date = datetime.date.today().isoformat()
    slug = repo_id.replace("/", "_").lower()
    gpu_short = args.gpu.lower().replace("-", "").replace("_", "")
    summary_dir = ROOT / "benchmarks"
    summary_dir.mkdir(exist_ok=True)
    base = summary_dir / f"{date}_{slug}_{args.num_gpus}x{gpu_short}.md"
    summary_path, n = base, 2
    while summary_path.exists():
        summary_path = base.with_stem(f"{base.stem}-{n}")
        n += 1

    lines = [
        f"# {repo_id} ({args.quant}) on {args.num_gpus}× {gpu}",
        "",
        "| | |",
        "|---|---|",
        f"| Date         | {date} |",
        f"| Model        | [{repo_id}](https://huggingface.co/{repo_id}) |",
        f"| Quant        | {args.quant} |",
        f"| GPU          | {args.num_gpus}× {gpu} |",
        f"| vast.ai host | machine {pick.get('host_id', '?')}, {pick.get('geolocation', '?')} |",
        f"| llama.cpp    | master @ `{build.group(1) if build else 'unknown'}` |",
        f"| Image        | `{args.image}` |",
        f"| Instance     | {instance_id} |",
        f"| $/hr         | ${pick['dph_total']:.3f} |",
        "",
        "## Command",
        "",
        "```bash",
        f"./bench.py {args.model_url} \\",
        f"    --gpu {args.gpu} --num-gpus {args.num_gpus} \\",
        f"    --bin {args.bin} \\",
        f"    --params {shlex.quote(args.params)}",
        "```",
        "",
        "## Result",
        "",
    ]
    if timing:
        lines += ["```", f"[ Prompt: {timing.group(1)} t/s | Generation: {timing.group(2)} t/s ]", "```"]
    else:
        lines.append("Timing trailer not found in output — run likely failed before generation.")

    lines += ["", "## Raw output", "", f"`results/{instance_id}.out` (not in git)."]
    summary_path.write_text("\n".join(lines) + "\n")
    return summary_path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("model_url", help="Hugging Face model URL, e.g. https://huggingface.co/owner/repo")
    p.add_argument("--gpu", required=True, help="GPU type, e.g. rtx-5060ti")
    p.add_argument("--num-gpus", type=int, default=1)
    p.add_argument("--params", default="", help="extra flags passed verbatim to the benchmark binary")
    p.add_argument("--bin", default="llama-bench",
                   help="llama.cpp binary to run (llama-bench, llama-cli, llama-server)")
    p.add_argument("--quant", default="Q4_K_M", help="quant substring to match in GGUF filenames")
    p.add_argument("--disk", type=int, default=120, help="instance disk size in GB")
    p.add_argument("--cpu-ram", type=int, default=16,
                   help="minimum host CPU RAM in GB (raise for MoE CPU offload)")
    p.add_argument("--image", default="nvidia/cuda:12.8.0-cudnn-devel-ubuntu22.04")
    p.add_argument("--max-hourly", type=float, help="reject offers above this $/hr")
    p.add_argument("--yes", action="store_true", help="skip interactive offer confirmation")
    p.add_argument("--keep", action="store_true", help="leave the instance running on exit")
    p.add_argument("--ssh-pubkey", default="~/.ssh/id_rsa.pub",
                   help="local public key to attach to the rented instance")
    args = p.parse_args()

    gpu = normalize_gpu(args.gpu)
    repo_id = parse_hf_url(args.model_url)

    print(f"GPU       : {gpu} x{args.num_gpus}")
    print(f"Model     : {repo_id} (quant match: {args.quant})")
    print(f"Binary    : {args.bin}")
    print(f"Params    : {args.params}")

    print("\nSearching offers...")
    offers = search_offers(gpu, args.num_gpus, args.disk, args.cpu_ram, args.max_hourly)
    if not offers:
        print(f"no matching offers for {gpu} x{args.num_gpus}", file=sys.stderr)
        return 1

    pick = offers[0]
    print(f"\nTop offer: id={pick['id']}  ${pick['dph_total']:.3f}/hr  "
          f"DLP={pick['dlperf']:.1f}  DLP/$={pick['dlperf_per_dphtotal']:.1f}  "
          f"{pick['cpu_name'].split()[0]} {pick['cpu_cores']}c  "
          f"{pick['geolocation']}")
    if not args.yes and input("Rent this? [y/N] ").strip().lower() != "y":
        return 2

    # Stage benchmark config files via onstart so they exist before we SSH in.
    onstart = "; ".join([
        f"echo {shlex.quote(repo_id)} > /root/.bench_repo",
        f"echo {shlex.quote(args.quant)} > /root/.bench_quant",
        f"echo {shlex.quote(args.bin)}   > /root/.bench_bin",
        f"echo {shlex.quote(args.params)} > /root/.bench_params",
    ])

    print("\nCreating instance...")
    pubkey = Path(args.ssh_pubkey).expanduser()
    instance_id, info = None, None
    for cand in offers[:5]:
        print(f"  trying offer {cand['id']} (${cand['dph_total']:.3f}/hr, {cand['geolocation']})")
        candidate_id = create_instance(cand["id"], args.image, args.disk, onstart)
        if candidate_id is None:
            print(f"  offer {cand['id']} was snapped up, next")
            continue
        try:
            attach_ssh_key(candidate_id, pubkey)
            print(f"  attached key, waiting for SSH (instance {candidate_id})...")
            info = wait_ssh(candidate_id)
            print(f"  ssh root@{info['_ssh_host']} -p {info['_ssh_port']}")
            instance_id, pick = candidate_id, cand
            break
        except TimeoutError as e:
            print(f"  host {cand['id']} never SSH-ready: {e}; destroying and trying next")
            destroy_instance(candidate_id)
    if instance_id is None:
        print("no working offer in top 5", file=sys.stderr)
        return 1
    print(f"  instance id: {instance_id}")

    try:

        print("Uploading remote_setup.sh...")
        scp(info, str(REMOTE_SETUP), "/root/remote_setup.sh", direction="to")

        print("Running benchmark on remote (streamed below)...")
        rc = ssh_run(info, "bash /root/remote_setup.sh 2>&1 | tee /root/bench.log")
        if rc != 0:
            print(f"remote_setup.sh exited with {rc}", file=sys.stderr)

        print("\nFetching log + bench output...")
        out_dir = ROOT / "results"
        out_dir.mkdir(exist_ok=True)
        scp(info, "/root/bench.log", str(out_dir / f"{instance_id}.log"), direction="from")
        scp(info, "/root/bench.out", str(out_dir / f"{instance_id}.out"), direction="from")

        summary = write_summary(args, repo_id, gpu, pick, instance_id,
                                out_dir / f"{instance_id}.out")
        if summary:
            print(f"\nSummary written to {summary.relative_to(ROOT)}")
            print(summary.read_text())
        else:
            print(f"\nNo summary written (output file missing).")
        return rc
    finally:
        if args.keep:
            print(f"\nInstance {instance_id} left running (--keep).")
        else:
            print(f"\nDestroying instance {instance_id}...")
            destroy_instance(instance_id)


if __name__ == "__main__":
    sys.exit(main())
