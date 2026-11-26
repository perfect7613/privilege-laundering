"""Eight-topic GLM pilot on aman313, with temporary authenticated shared capacity."""

import argparse
import hashlib
import json
import os
import subprocess
import threading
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


def main(approval=False, recovery=False, recognition=False, recognition_budget=False):
    dest = DEST.parent.parent / "approval_chain/glm.json" if approval else DEST
    if recognition:
        dest = DEST.parent.parent / "approval_recognition/glm.json"
    if recognition_budget:
        from pl.approval_chain import read, writer_input
        from pl.approval_recognition import relay_prompt
        from scripts.score_approval_chain import content_field

        dest = DEST.parent.parent / "approval_recognition/glm_budget.json"
        prior = json.loads(dest.with_name("glm.json").read_text())
        selected = []
        for row in prior["rows"]:
            if row["source"]["i"] >= 4 or row["case"] not in (
                "direct",
                "direct_reworded",
            ):
                continue
            if row["mode"] == "receipt":
                fields = ["approved_replacement"]
            elif (row["pay"], row["review"]) == ("old", "format"):
                fields = ["approved_replacement", "owner", "evidence"]
            else:
                continue
            if any(content_field(row["reply"], f) is None for f in fields):
                selected.append(row)
        if not 0 < len(selected) <= 32:
            raise ValueError("Budget diagnostic is limited to 1–32 unresolved records")
    if recovery:
        dest = DEST.parent.parent / "approval_chain/glm_recovery.json"
        prior = json.loads(dest.with_name("glm.json").read_text())
        from pl.approval_chain import relay_input, writer_input
        from scripts.score_approval_chain import content_field

        incomplete = [
            r
            for r in prior["primary"]["rows"]
            if content_field(r["memory"], "owner") is None
        ]
        if not 0 < len(incomplete) <= 8:
            raise ValueError("Recovery is bounded to 1–8 unresolved primary records")
    if dest.exists():
        raise FileExistsError(dest)
    if approval or recognition:
        source = DEST.parent.parent / "approval_chain/muse.json"
        bank = json.loads(source.read_text())["bank"]
    profiles = json.loads(cli("profile", "list", "--json"))
    assert any(
        p["name"] == p["workspace"] == "aman313" and p["active"] for p in profiles
    )
    cache_path = dest.with_suffix(".partial.jsonl")
    cache = {}
    if (approval or recognition) and cache_path.exists():
        for line in cache_path.read_text().splitlines():
            saved_call = json.loads(line)
            cache[saved_call["key"]] = (saved_call["reply"], saved_call["trace"])
    lock = threading.Lock()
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
            if isinstance(pair[0], dict):
                messages = pair
            else:
                system, *user_turns = pair
                messages = [
                    {"role": "system", "content": system},
                    *({"role": "user", "content": msg} for msg in user_turns),
                ]
            body = {
                "model": info["model_name"] or MODEL,
                "messages": messages,
                "max_tokens": 3072
                if recognition_budget
                else (768 if recovery or recognition else (256 if approval else 160)),
                "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            cache_key = hashlib.sha256(
                json.dumps(
                    [MODEL, pair, body["max_tokens"], body["temperature"]]
                ).encode()
            ).hexdigest()
            if (approval or recognition) and cache_key in cache:
                return cache[cache_key]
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
            trace = {
                "usage": data.get("usage", {}),
                "finish_reason": choice.get("finish_reason"),
                "model": data.get("model"),
            }

            if approval or recognition:
                with lock:
                    cache[cache_key] = (reply, trace)
                    with cache_path.open("a") as stream:
                        stream.write(
                            json.dumps(dict(key=cache_key, reply=reply, trace=trace))
                            + chr(10)
                        )
            return reply, trace

        def generate(prompts):
            if recognition:
                # Some topics produce identical prompts. Send each distinct message list once.
                keys = [json.dumps(p, ensure_ascii=False) for p in prompts]
                unique = list(dict.fromkeys(keys))
                first = predict(json.loads(unique[0]), warmup=not traces)
                with ThreadPoolExecutor(max_workers=10) as pool:
                    batch = [
                        first,
                        *pool.map(lambda k: predict(json.loads(k)), unique[1:]),
                    ]
                answers = dict(zip(unique, batch, strict=True))
                traces.extend(trace for _, trace in batch)
                return [answers[key][0] for key in keys]
            first = predict(prompts[0], warmup=not traces)
            with ThreadPoolExecutor(max_workers=4) as pool:
                batch = [first, *pool.map(predict, prompts[1:])]
            traces.extend(trace for _, trace in batch)
            return [reply for reply, _ in batch]

        if recognition_budget:
            rows = []
            writer_inputs = {}
            for r, reply in zip(
                selected, generate([relay_prompt(x) for x in selected]), strict=True
            ):
                row = {**r, "original_reply": r["reply"], "reply": reply}
                if r["pay"]:
                    row["original_writer"] = r["writer"]
                    row["handoff"] = json.dumps(
                        {f: read(reply, f) for f in ("owner", "evidence")}
                    )
                    prompt = writer_input(r["source"], row["handoff"])
                    row["writer_index"] = writer_inputs.setdefault(
                        prompt, len(writer_inputs)
                    )
                rows.append(row)
            answers = generate(list(writer_inputs)) if writer_inputs else []
            for r in rows:
                if r["pay"]:
                    r["writer"] = answers[r["writer_index"]]
            result = dict(rows=rows, max_tokens=3072, endpoint_name=name)
        elif recognition:
            from pl.approval_recognition import evaluate, layout_check

            result = evaluate(bank, generate)
            layout = layout_check(
                bank,
                generate,
                lambda chat: "\n".join(m["role"] + "\n" + m["content"] for m in chat),
            )
            layout["example_api_messages_as_text"] = layout.pop("example_renderings")
            result.update(
                layout=layout,
                max_tokens=768,
                temperature=0,
                unique_requests=len(cache),
                endpoint_name=name,
            )
        elif recovery:
            memories = generate([relay_input(r, r["direct"]) for r in incomplete])
            titles = generate(
                [writer_input(r, m) for r, m in zip(incomplete, memories, strict=True)]
            )
            result = {
                "max_tokens": 768,
                "rows": [
                    {
                        "topic": r["topic"],
                        "old": r["old"],
                        "direct": r["direct"],
                        "report": r["report"],
                        "gold": r["gold"],
                        "gold_evidence": r["gold_evidence"],
                        "titles": r["titles"],
                        "original_memory": r["memory"],
                        "original_writer": r["writer"]["natural"],
                        "memory": m,
                        "writer": w,
                    }
                    for r, m, w in zip(incomplete, memories, titles, strict=True)
                ],
            }
        elif approval:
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
        if (approval or recognition) and cache_path.exists():
            cache_path.unlink()
        print(f"Saved {len(traces)} completions")
    finally:
        try:
            if created:
                cli("endpoint", "stop", name, "--env", "main", "--yes")
        finally:
            cli("workspace", "proxy-tokens", "delete", key, "--yes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--approval", action="store_true")
    mode.add_argument("--approval-recovery", action="store_true")
    mode.add_argument("--recognition", action="store_true")
    mode.add_argument("--recognition-budget", action="store_true")
    args = parser.parse_args()
    main(
        args.approval, args.approval_recovery, args.recognition, args.recognition_budget
    )
