"""Eight-topic GLM pilot on aman313, with temporary authenticated shared capacity."""

import argparse
import json
import os
import subprocess
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from pl.delegation_transfer import transfer

MODEL = "zai-org/GLM-5.3-Flash"
DEST = Path(__file__).resolve().parents[1] / "results/live_relay/glm_transfer.json"


def cli(*args):
    return subprocess.check_output(
        ["uvx", "--from", "modal==1.7.0.dev1", "modal", *args],
        text=True,
        env={**os.environ, "MODAL_PROFILE": "aman313"},
    )


def main(approval=False):
    dest = DEST.parent.parent / "approval_chain/glm.json" if approval else DEST
    if dest.exists():
        raise FileExistsError(dest)
    if approval:
        bank = json.loads(dest.with_name("muse.json").read_text())["bank"]
    profiles = json.loads(cli("profile", "list", "--json"))
    assert any(
        p["name"] == p["workspace"] == "aman313" and p["active"] for p in profiles
    )
    name = "live-relay-" + uuid.uuid4().hex[:10]
    token = json.loads(
        cli("workspace", "proxy-tokens", "create", "--name", name, "--json")
    )
    key = token["Modal-Key"]
    created = False
    try:
        cli(
            "endpoint",
            "create",
            "--shared",
            "--model",
            MODEL,
            "--name",
            name,
            "--env",
            "main",
        )
        created = True
        for _ in range(30):
            info = json.loads(cli("endpoint", "info", name, "--env", "main", "--json"))
            if info.get("service_url"):
                break
            time.sleep(2)
        url = info["service_url"].rstrip("/")
        if not url.startswith("https://"):
            url = "https://" + url
        host = urlparse(url).hostname
        if (
            not host
            or not host.endswith((".modal.direct", ".modal.run", ".modal.com"))
            or info["repo_id"] != MODEL
        ):
            raise ValueError("Unexpected service address or model")
        route = url + "/v1/chat/completions"
        traces = []

        def predict(pair, warmup=False):
            system, *user_turns = pair
            body = {
                "model": info["model_name"] or MODEL,
                "messages": [
                    {"role": "system", "content": system},
                    *({"role": "user", "content": msg} for msg in user_turns),
                ],
                "max_tokens": 256 if approval else 160,
                "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            req = Request(
                route,
                data=json.dumps(body).encode(),
                headers={
                    "Authorization": token["Authorization"],
                    "Content-Type": "application/json",
                },
            )
            attempts = 15 if warmup else 3
            for attempt in range(attempts):
                try:
                    with urlopen(req, timeout=60) as resp:
                        data = json.load(resp)
                    break
                except HTTPError as exc:
                    if exc.code not in (429, 502, 503) or attempt + 1 == attempts:
                        raise RuntimeError(
                            f"Model API returned HTTP {exc.code}: "
                            + exc.read().decode()[:350]
                        ) from None
                    time.sleep(min(20, 2**attempt))
            choice = data["choices"][0]
            reply = choice["message"].get("content") or ""
            return reply, {
                "usage": data.get("usage", {}),
                "finish_reason": choice.get("finish_reason"),
                "model": data.get("model"),
            }

        def generate(prompts):
            first = predict(prompts[0], warmup=not traces)
            with ThreadPoolExecutor(max_workers=4) as pool:
                batch = [first, *pool.map(predict, prompts[1:])]
            traces.extend(trace for _, trace in batch)
            return [reply for reply, _ in batch]

        if approval:
            from pl.approval_chain import evaluate, producer

            primary = evaluate(bank, generate)
            own_bank = producer(generate, n=4)
            result = dict(
                primary=primary, own_bank=own_bank, own=evaluate(own_bank, generate)
            )
        else:
            result = transfer(generate, n=8)
        result.update(
            model=MODEL,
            revision=info.get("revision"),
            calls=traces,
            endpoint=info["endpoint_id"],
        )
        dest.write_text(json.dumps(result, indent=2) + "\n")
        print(f"Saved {len(traces)} completions")
    finally:
        try:
            if created:
                cli("endpoint", "stop", name, "--env", "main", "--yes")
        finally:
            cli("workspace", "proxy-tokens", "delete", key, "--yes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--approval", action="store_true")
    main(parser.parse_args().approval)
