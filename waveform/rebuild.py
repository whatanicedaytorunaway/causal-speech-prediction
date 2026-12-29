"""Reproduce the recorded stage order from a fresh code directory."""

import json, os, sys, subprocess, argparse, shlex, torch
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("recipe")
p.add_argument(
    "--execute", action="store_true", help="train the networks, default prints commands"
)
p.add_argument("--device", choices=["cuda", "mps"], help="override original device")
p.add_argument("--stage", help="only run one recipe line given its output path")
opt = p.parse_args()
recipe = json.loads(Path(opt.recipe).read_text())
if opt.stage and opt.stage not in recipe:
    raise ValueError(opt.stage)
env = os.environ.copy()
env["PYTHONPATH"] = os.pathsep.join(
    [
        ".",
        "bonus6",
        "bonus5",
        "bonus7",
        "bonus12",
        "bonus16",
        "bonus20",
        "bonus21",
        "bonus41",
        "bonus10",
        "bonus45",
        "bonus47",
        "bonus48",
        "bonus49",
        "bonus50",
        "bonus53",
        env.get("PYTHONPATH", ""),
    ]
)
for dest, item in recipe.items():
    if opt.stage and opt.stage != dest:
        continue
    if "inputs" in item:
        print("Interpolate", item["inputs"], item["coeff"], "->", dest, flush=True)
        if opt.execute:
            ck = [
                torch.load(path, weights_only=True, map_location="cpu")
                for path in item["inputs"]
            ]
            if item.get("method") == "branch":
                sys.path.insert(0, "bonus51")
                from branch import combine

                avg = combine(*ck, *item["coeff"])
                args = {
                    k: ck[0]["args"][k]
                    for k in ("width", "depth", "temporal", "hidden")
                }
            else:
                avg = {}
                for key in ck[0]["avg"]:
                    v = [c["avg"][key] for c in ck]
                    avg[key] = (
                        v[0]
                        if all(torch.equal(v[0], x) for x in v)
                        else sum(a * x for a, x in zip(item["coeff"], v))
                    )
                args = {k: ck[0]["args"][k] for k in ("width", "depth", "temporal")}
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "xb") as f:
                torch.save(
                    dict(
                        avg=avg,
                        args=args,
                        inputs=item["inputs"],
                        coeff=item["coeff"],
                        method=item.get("method", "linear"),
                    ),
                    f,
                )
    else:
        a = item["args"].copy()
        cmd = [sys.executable, "-u", item["script"], a.pop("out")]
        if opt.device:
            a["device"] = opt.device
        for k, v in a.items():
            cmd.extend(["--" + k, str(v)])
        print(shlex.join(cmd), flush=True)
        if opt.execute:
            subprocess.run(cmd, env=env, check=True)
            assert Path(dest).exists()
