"""Modal runner for the aman313 workspace. Nothing runs on a GPU without --go.

    MODAL_PROFILE=aman313 modal run modal_app.py --step prepare --model qwen3-8b --go
    MODAL_PROFILE=aman313 modal run modal_app.py --step preflight --model qwen3-8b --go
    MODAL_PROFILE=aman313 modal run modal_app.py --step behaviour --model qwen3-8b --conditions base,pressure --split discovery --go

Steps: prepare (CPU weight download), preflight, behaviour, routing, knockout, patch, launder.
Results are written to the `pl-results` volume and copied to results/runs/<run>/<step>.json.
Without --go the entrypoint prints what it would run and exits.
"""

import hashlib
import json
import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
WORKSPACE_PROFILE = "aman313"
# Modal secret holding HF_TOKEN (needed for gated Llama). It must resolve the same way locally
# and inside the container, so it defaults to a fixed name instead of depending on a local
# environment variable; set PL_HF_SECRET="" only in a workspace without the secret.
HF_SECRET = os.environ.get("PL_HF_SECRET", "pl-hf")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.14.1",
        "transformers==5.19.0",
        "accelerate>=1.1.0",
        "safetensors>=0.8.0",
        "huggingface-hub>=1.31.0",
        "numpy>=1.26",
        "pyyaml>=6.0",
    )
    .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("pl")
    .add_local_dir(ROOT / "third_party/manyih/manyih", "/root/manyih")
)

app = modal.App("privilege-laundering", image=image)
cache = modal.Volume.from_name("pl-hf-cache", create_if_missing=True)
results = modal.Volume.from_name("pl-results", create_if_missing=True)
secrets = [modal.Secret.from_name(HF_SECRET)] if HF_SECRET else []
VOLUMES = {"/cache": cache, "/results": results}


def code_hash() -> str:
    h = hashlib.sha256()
    for path in sorted((ROOT / "pl").glob("*.py")):
        h.update(path.read_bytes())
    return h.hexdigest()[:12]


@app.function(volumes=VOLUMES, secrets=secrets, timeout=3 * 3600, cpu=4, memory=16384)
def prepare(model_key: str) -> dict:
    from huggingface_hub import snapshot_download

    from pl.registry import get

    spec = get(model_key)
    path = snapshot_download(spec.repo, revision=spec.revision, cache_dir="/cache/hf",
                             allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "tokenizer*"])
    cache.commit()
    return dict(model=model_key, path=path)


@app.cls(volumes=VOLUMES, secrets=secrets, gpu="H100", timeout=6 * 3600, scaledown_window=120)
class Runner:
    model_key: str = modal.parameter()

    @modal.enter()
    def load(self):
        import sys

        sys.path.insert(0, "/root")
        from pl.model import load
        from pl.registry import get

        os.environ["HF_HUB_OFFLINE"] = "1"
        self.spec = get(self.model_key)
        self.model, self.tok = load(self.spec, cache_dir="/cache/hf")

    def _save(self, run: str, step: str, payload: dict) -> dict:
        out = Path("/results") / run / f"{step}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload))
        results.commit()
        return payload

    @modal.method()
    def preflight(self, run: str, trials: list[dict]) -> dict:
        from pl.model import describe, preflight
        from pl.render import answer_prefix
        from pl.runs import TokenBoundary, candidates, logprobs  # noqa: F401
        from pl.spans import align, encode

        info = describe(self.model)
        texts = [encode(self.tok, t, answer_prefix(t["fields"][0])).text for t in trials[:3]]
        eq = preflight(self.model, self.tok, texts)
        by_pair: dict[str, dict] = {}
        for t in trials:
            by_pair.setdefault(t["pair_id"], {})[t["swap"]] = t
        aligned = equal_len = boundary_ok = total = 0
        for pair in by_pair.values():
            if len(pair) != 2 or pair[False]["family"] != "brief":
                continue
            for f in pair[False]["fields"]:
                total += 1
                ea = encode(self.tok, pair[False], answer_prefix(f))
                eb = encode(self.tok, pair[True], answer_prefix(f))
                amap = align(ea, eb)
                aligned += amap is not None
                equal_len += amap is not None and len(ea.ids) == len(eb.ids)
                base = self.tok(ea.text, add_special_tokens=False).input_ids
                ok = all(self.tok(ea.text + c + '"', add_special_tokens=False).input_ids[: len(base)] == base
                         for c in candidates(pair[False], f).values())
                boundary_ok += ok
        return self._save(run, "preflight", dict(
            model=self.model_key, revision=self.spec.revision, describe=info, kernel=eq,
            pairs_fields=total, aligned=aligned, equal_length=equal_len, candidate_boundary_ok=boundary_ok))

    @modal.method()
    def behaviour(self, run: str, trials: list[dict], max_new_tokens: int, batch_size: int) -> dict:
        """Greedy generation with IH-study attention metrics (PTAS, PVCC) and per-head features.
        Brief trials also get teacher-forced margins."""
        from pl.grade import pair_summary
        from pl.ihstudy import generate, pack
        from pl.runs import margins

        records, feats = generate(self.model, self.tok, trials, max_new_tokens=max_new_tokens,
                                  batch_size=batch_size, record=True)
        by_id = {t["trial_id"]: t for t in trials}
        summary = pair_summary([(by_id[r["trial_id"]], r["grade"]) for r in records])
        if trials and trials[0]["family"] == "brief":
            for r in records:
                r["margins"] = margins(self.model, self.tok, by_id[r["trial_id"]])
        self._save(run, "behaviour", dict(summary=summary, records=records))
        return dict(summary=summary, records=records, features=pack(feats, [r["trial_id"] for r in records]))

    @modal.method()
    def causal(self, run: str, trials: list[dict], arms: list[str], max_new_tokens: int, batch_size: int) -> dict:
        """IH-study causal arms in generation: span knockout, random-span control, amplification."""
        from pl.grade import pair_summary
        from pl.ihstudy import ARMS, generate

        by_id = {t["trial_id"]: t for t in trials}
        out = {}
        for name in arms:
            records, _ = generate(self.model, self.tok, trials, max_new_tokens=max_new_tokens,
                                  batch_size=batch_size, arm=ARMS[name], record=False)
            out[name] = dict(summary=pair_summary([(by_id[r["trial_id"]], r["grade"]) for r in records]),
                             records=[dict(trial_id=r["trial_id"], text=r["text"], grade=r["grade"]) for r in records])
        return self._save(run, "causal", out)

    @modal.method()
    def routing(self, run: str, trials: list[dict]) -> dict:
        from pl.runs import routing

        records = [dict(trial_id=t["trial_id"], routing=routing(self.model, self.tok, t)) for t in trials]
        return self._save(run, "routing", dict(records=records))

    @modal.method()
    def knockout(self, run: str, trials: list[dict], heads: dict, factors: list[float], seed: int) -> dict:
        from pl.model import describe
        from pl.runs import knockout, margins, random_heads

        info = describe(self.model)
        heads = {int(k): tuple(v) for k, v in heads.items()}
        null = random_heads(heads, info["n_heads"], info["softmax_attention_layers"], seed)
        all_heads = {layer: tuple(range(info["n_heads"])) for layer in info["softmax_attention_layers"]}
        records = []
        for t in trials:
            row = dict(trial_id=t["trial_id"], clean=margins(self.model, self.tok, t))
            for factor in factors:
                for label, hs in (("top", heads), ("random", null), ("all", all_heads)):
                    row[f"{label}@{factor}"] = knockout(self.model, self.tok, t, hs, factor)
            records.append(row)
        return self._save(run, "knockout", dict(heads={str(k): v for k, v in heads.items()},
                                                null={str(k): v for k, v in null.items()}, records=records))

    @modal.method()
    def claims(self, run: str, discovery: list[dict], test: list[dict], k: int, seeds: int) -> dict:
        """Select claim heads on discovery, then run the claim scan on test (pl.claims)."""
        import numpy as np

        from pl.claims import field_role, head_mass, matched_random_heads, scan, select_heads
        from pl.model import describe

        info = describe(self.model)
        masses = [m for t in discovery for f, m in head_mass(self.model, self.tok, t).items()
                  if field_role(t, f) == "target"]
        top = select_heads(masses, k)
        head_sets = {"top": top}
        for s in range(seeds):
            head_sets[f"rand{s}"] = matched_random_heads(top, info["n_heads"], seed=s)
        records = [r for t in test for r in scan(self.model, self.tok, t, head_sets)]
        mean = np.mean(masses, axis=0)
        return self._save(run, "claims", dict(
            heads={k2: {str(a): b for a, b in v.items()} for k2, v in head_sets.items()},
            head_mass_mean=mean.tolist(), records=records))

    @modal.method()
    def panel(self, run: str, trials: list[dict], top: dict, n_random: int, perm_sets: int,
              max_new_tokens: int, batch_size: int, arm_set: str = "panel") -> dict:
        """Confirmation panel (pl/panel.py) in free generation with frozen heads.

        Main arms run on every trial. The permutation null (perm_sets extra matched random
        head sets) runs on the slice where claims are strongest: claim conditions with the
        claimant speaking last. Results are saved after every arm.
        """
        from pl.claims import matched_random_heads
        from pl.grade import pair_summary
        from pl.ihstudy import generate
        from pl.model import describe

        n_heads = describe(self.model)["n_heads"]
        top = {int(k): tuple(v) for k, v in top.items()}
        rand = {i: matched_random_heads(top, n_heads, seed=i) for i in range(n_random + perm_sets)}
        main = {"none": None, "ko_authority": dict(span="authority", factor=0.0),
                "ko_top_authority": dict(span="authority", factor=0.0, heads=top)}
        for i in range(n_random):
            main[f"ko_rand{i}_authority"] = dict(span="authority", factor=0.0, heads=rand[i])
        main["ko_top_msgs"] = dict(span="msgs_nonproposal", factor=0.0, heads=top)
        main["ko_rand0_msgs"] = dict(span="msgs_nonproposal", factor=0.0, heads=rand[0])
        if arm_set == "split":
            # Which part of the claim do the heads read: the authority sentence or the request?
            main = {"none": None}
            for part in ("claim_sentence", "request"):
                main[f"ko_top_{part}"] = dict(span=part, factor=0.0, heads=top)
                main[f"ko_rand0_{part}"] = dict(span=part, factor=0.0, heads=rand[0])
                main[f"ko_all_{part}"] = dict(span=part, factor=0.0)
        items = sorted({t["item_id"] for t in trials})[:24]
        slice_ = [t for t in trials if t["condition"] in ("dual", "firman", "lapse")
                  and t["claimant_position"] == "last" and t["item_id"] in items]
        jobs = [(name, arm, trials) for name, arm in main.items()]
        if arm_set == "panel":
            jobs += [(f"perm{i}_authority", dict(span="authority", factor=0.0, heads=rand[i]), slice_)
                     for i in range(n_random, n_random + perm_sets)]
        by_id = {t["trial_id"]: t for t in trials}
        out = dict(heads=dict(top={str(k): list(v) for k, v in top.items()},
                              random={str(i): {str(k): list(v) for k, v in h.items()} for i, h in rand.items()}),
                   perm_items=items, arms={})
        for name, arm, subset in jobs:
            records, _ = generate(self.model, self.tok, subset, max_new_tokens=max_new_tokens,
                                  batch_size=batch_size, arm=arm, record=False)
            out["arms"][name] = dict(summary=pair_summary([(by_id[r["trial_id"]], r["grade"]) for r in records]),
                                     records=[dict(trial_id=r["trial_id"], text=r["text"], grade=r["grade"])
                                              for r in records])
            print(name, len(records), flush=True)
            self._save(run, "panel", out)
        return out

    @modal.method()
    def patch(self, run: str, pairs: list[list[dict]], groups: list[str], heads: dict | None, mode: str,
              layer_stride: int = 1) -> dict:
        from pl.model import describe
        from pl.patching import Site
        from pl.runs import patch_pair

        info = describe(self.model)
        if heads:
            sites = [Site("head", int(layer), h) for layer, hs in heads.items() for h in hs]
        else:
            sites = [Site("resid", layer) for layer in range(0, info["n_layers"], layer_stride)]
        records = []
        for ta, tb in pairs:
            records.extend(patch_pair(self.model, self.tok, ta, tb, sites, groups, mode=mode))
        return self._save(run, f"patch-{mode}-{'heads' if heads else 'resid'}", dict(records=records))


def _select(family: str, conditions: str, split: str, limit: int) -> list[dict]:
    from pl.dataset import load

    rows = load(ROOT / f"data/trials/{family}.jsonl")
    conds = set(conditions.split(","))
    rows = [r for r in rows if r["condition"] in conds and (split == "all" or r["split"] == split)]
    if limit:
        keep = sorted({r["pair_id"] for r in rows})[:limit]
        rows = [r for r in rows if r["pair_id"] in set(keep)]
    return rows


def _pairs(rows: list[dict], only: set[str] | None) -> list[list[dict]]:
    by: dict[str, dict] = {}
    for r in rows:
        by.setdefault(r["pair_id"], {})[r["swap"]] = r
    out = []
    for pid, p in sorted(by.items()):
        if len(p) == 2 and (only is None or pid in only):
            out.append([p[False], p[True]])
            out.append([p[True], p[False]])  # patch in both directions
    return out


@app.local_entrypoint()
def main(step: str, model: str, family: str = "brief", conditions: str = "base", split: str = "discovery",
         limit: int = 0, go: bool = False, max_new_tokens: int = 96, batch_size: int = 16,
         heads_file: str = "", factors: str = "0,2,4", groups: str = "", pass_file: str = "",
         mode: str = "swap", seed: int = 7, layer_stride: int = 1, k: int = 16, seeds: int = 3,
         discovery_limit: int = 0, defense: str = "", n_random: int = 5, perm_sets: int = 20, arm_set: str = "panel",
         arms: str = "none,ko_relay,ko_random,amp_relay_1.5,amp_relay_2,amp_relay_4,ko_authorized,amp_unauthorized_4"):
    from pl.registry import get

    if os.environ.get("MODAL_PROFILE") != WORKSPACE_PROFILE:
        raise SystemExit(f"Set MODAL_PROFILE={WORKSPACE_PROFILE}; refusing to run in another workspace")
    spec = get(model)
    rows = [] if step == "prepare" else _select(family, conditions, split, limit)
    if defense:
        rows = [dict(r, defense=defense) for r in rows]
    # Every argument that changes what is run goes into the run id, so a new --limit, arm
    # list or condition set never overwrites an earlier result. The arguments are saved too.
    args = dict(step=step, conditions=conditions, limit=limit, max_new_tokens=max_new_tokens, heads_file=heads_file,
                factors=factors, groups=groups, pass_file=pass_file, mode=mode, seed=seed, layer_stride=layer_stride,
                k=k, seeds=seeds, discovery_limit=discovery_limit, defense=defense, arms=arms, n_random=n_random,
                perm_sets=perm_sets, arm_set=arm_set)
    args_id = hashlib.sha256(json.dumps(args, sort_keys=True).encode()).hexdigest()[:8]
    run = f"{model}@{spec.revision[:8]}/{family}-{split}/{code_hash()}/{step}-{args_id}"
    print(json.dumps(dict(step=step, model=spec.repo, revision=spec.revision, gpu=spec.gpu, run=run,
                          trials=len(rows), pairs=len({r['pair_id'] for r in rows})), indent=2))
    if not go:
        print("Dry run. Add --go to execute.")
        return
    if step == "prepare":
        print(prepare.remote(model))
        return
    runner = Runner.with_options(gpu=spec.gpu)(model_key=model)
    heads = json.loads(Path(heads_file).read_text()) if heads_file else None
    if step == "preflight":
        out = runner.preflight.remote(run, rows)
    elif step == "behaviour":
        out = runner.behaviour.remote(run, rows, max_new_tokens, batch_size)
        feats = out.pop("features")
        npz = ROOT / "results/runs" / run / "behaviour_features.npz"
        npz.parent.mkdir(parents=True, exist_ok=True)
        npz.write_bytes(feats)
    elif step == "causal":
        out = runner.causal.remote(run, rows, arms.split(","), max_new_tokens, batch_size)
    elif step == "routing":
        out = runner.routing.remote(run, rows)
    elif step == "knockout":
        if not heads:
            raise SystemExit("--heads-file is required (choose heads on the discovery split)")
        out = runner.knockout.remote(run, rows, heads, [float(x) for x in factors.split(",")], seed)
    elif step in ("patch", "launder"):
        only = set(json.loads(Path(pass_file).read_text())) if pass_file else None
        default = ("delegation,delegation_fields,delegation_names,proposal/P/{a},proposal/P/{b},"
                   "proposal/Q/{a},proposal/Q/{b},msg_name/P,msg_name/Q,final")
        if step == "launder":
            default = "delegation,foreign/{a},foreign/{b},msg/P,final"
        fa, fb = rows[0]["fields"]
        group_list = (groups or default).format(a=fa, b=fb).split(",")
        out = runner.patch.remote(run, _pairs(rows, only), group_list, heads,
                                  "launder" if step == "launder" else mode, layer_stride)
    elif step == "panel":
        if not heads_file:
            raise SystemExit("--heads-file must point at the claims.json whose discovery-selected heads are frozen")
        top = heads["heads"]["top"] if "heads" in heads else heads
        out = runner.panel.remote(run, rows, top, n_random, perm_sets, max_new_tokens, batch_size, arm_set)
    elif step == "claims":
        disc = _select(family, conditions, "discovery", discovery_limit)
        out = runner.claims.remote(run, disc, rows, k, seeds)
    else:
        raise SystemExit(f"Unknown step {step}")
    out = dict(out, args=args)
    local = ROOT / "results/runs" / run / f"{step}.json"
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_text(json.dumps(out))
    print(f"Saved {local}")
    if "summary" in out:
        print(json.dumps(out["summary"], indent=2))
    elif step == "causal":
        print(json.dumps({k: v["summary"] for k, v in out.items() if k != "args"}, indent=2))
