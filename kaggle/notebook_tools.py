"""Helpers for run_on_kaggle.py: packages, language model, app, screenshots and the report."""

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "kaggle_output"
MODEL = os.getenv("TEST_MODEL", "qwen2.5:7b")  # Apache 2.0, 4.7 GB
results, errors, processes = {}, {}, []
started_at = time.time()


def say(text: str):
    print(f"[{(time.time() - started_at) / 60:4.1f} min] {text}", flush=True)


def record(name: str, values):
    results[name] = values
    say(f"{name}: {json.dumps(values, ensure_ascii=False)}")


def attempt(name: str, work, *args):
    """Run one part. If it fails, print the reason and go on with the next part."""
    say(f"START {name}")
    try:
        return work(*args)
    except Exception:
        errors[name] = traceback.format_exc()
        say(f"ERROR in {name}\n{errors[name]}")


def shell(command: str, **options) -> str:
    done = subprocess.run(command, shell=True, capture_output=True, text=True, errors="replace", **options)
    if done.returncode:
        raise RuntimeError(f"{command}\n{(done.stdout + done.stderr)[-6000:]}")
    return done.stdout


def prepare():
    OUTPUT.mkdir(exist_ok=True)
    if not os.getenv("PACKAGES_READY"):
        shell(f'"{sys.executable}" -m pip install -q -r "{ROOT / "requirements-dev.txt"}" playwright pandas pyarrow')
        shell(f'"{sys.executable}" -m playwright install --with-deps chromium')


def run_tests():
    checks = {"tests": "pytest -q", "ruff": "ruff check ."}
    for name, command in checks.items():
        text = shell(f'"{sys.executable}" -m {command}', cwd=ROOT)
        record(name, text.strip().splitlines()[-1])


def wait_for(url: str, seconds: int = 90):
    end = time.time() + seconds
    while time.time() < end:
        try:
            if httpx.get(url, timeout=5).is_success:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"{url} did not answer within {seconds} seconds")


def start(command: list[str], ready_url: str, **env) -> subprocess.Popen:
    log = open(OUTPUT / "programs.log", "a")
    process = subprocess.Popen(command, cwd=ROOT, env={**os.environ, **env}, stdout=log, stderr=log)
    processes.append(process)
    wait_for(ready_url)
    return process


def model_urls() -> list[str]:
    """The running language models. TEST_LLM_URLS names servers that are there already, else one is started for each GPU."""
    ready = os.getenv("TEST_LLM_URLS", "")
    if ready:
        return ready.split(",")
    if not shutil.which("ollama"):
        shell("apt-get update -qq && apt-get install -y -qq zstd && curl -fsSL https://ollama.com/install.sh | sh")
    gpus = len(shell("nvidia-smi -L").splitlines())
    urls = []
    for number in range(gpus):
        address = f"127.0.0.1:{11500 + number}"
        env = {"OLLAMA_HOST": address, "CUDA_VISIBLE_DEVICES": str(number), "OLLAMA_NUM_PARALLEL": "4",
               "OLLAMA_CONTEXT_LENGTH": "8192", "OLLAMA_KEEP_ALIVE": "2h"}
        start(["ollama", "serve"], f"http://{address}/v1/models", **env)
        if number == 0:
            shell(f"ollama pull {MODEL}", env={**os.environ, **env})
        urls.append(f"http://{address}/v1")
    return urls


def side_by_side(work, items: list, workers: int = 8) -> list:
    """Call `work` for all items, several at a time. The order of the results is the order of the items."""
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(work, items))


def share(right: int, count: int) -> str:
    """For example "90% (45 of 50, 95% range 79% to 96%)", with the Wilson range."""
    if not count:
        return "none"
    z, p = 1.96, right / count
    middle, half = p + z * z / (2 * count), z * ((p * (1 - p) + z * z / (4 * count)) / count) ** 0.5
    low, high = (middle - half) / (1 + z * z / count), (middle + half) / (1 + z * z / count)
    return f"{p:.1%} ({right} of {count}, 95% range {max(low, 0):.1%} to {min(high, 1):.1%})"


def take_screenshots(url: str, use_page):
    """Use the page like a visitor and save it at computer width and at phone width."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as player:
        browser = player.chromium.launch()
        page = browser.new_page(viewport={"width": 1360, "height": 900}, color_scheme="light")
        page.set_default_timeout(90_000)
        problems = []
        page.on("pageerror", lambda error: problems.append(str(error)))
        try:
            page.goto(url)
            use_page(page)
            page.wait_for_timeout(500)
        finally:
            page.screenshot(path=str(OUTPUT / "page.png"), full_page=True)
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_timeout(500)
        fits = page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        page.screenshot(path=str(OUTPUT / "page-phone.png"), full_page=True)
        record("page", {"script errors": problems, "fits a phone": fits})
        browser.close()


def finish():
    for process in processes:
        process.terminate()
    report = {"model": MODEL, "minutes": round((time.time() - started_at) / 60, 1), "results": results, "errors": errors}
    (OUTPUT / "kaggle_results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("FINISHED WITH ERRORS: " + ", ".join(errors) if errors else "ALL DONE", flush=True)
    sys.exit(1 if errors else 0)
