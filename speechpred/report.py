"""Pair test utterances and generate descriptive tables, curves, and case IDs."""

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".local-cache/matplotlib").resolve()))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from speechpred.data import load_json, write_json

CODECS = ("encodec", "facodec")
METRICS = ("stoi", "pesq", "dnsmos")
PAPER = {
    "facodec": {
        "Table 2 proposed / Table 4 FACodec prediction": (0.849, 3.221, 3.558),
        "Table 3 Token2Token (discrete input and output)": (0.618, 2.424, 2.714),
        "Table 3 smaller continuous model": (0.821, 3.073, 3.343),
        "Table 4 FACodec oracle": (0.889, 3.420, 3.659),
    },
    "encodec": {
        "Table 4 EnCodec prediction": (0.616, 2.923, 3.416),
        "Table 4 EnCodec oracle": (0.845, 3.220, 3.647),
    },
}


def read_results(run, codec, protocol):
    base = run / codec / protocol
    info = load_json(base / "summary.json")
    with (base / "utterances.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    data = {row["id"]: row for row in rows}
    if len(data) != info["eligible_count"] or len(rows) != len(data):
        raise ValueError(f"incomplete or duplicated evaluation: {base}")
    return info, data


def cluster_interval(diffs, speakers, seed=4242):
    rng = np.random.default_rng(seed)
    choices = np.unique(speakers)
    groups = [diffs[speakers == label] for label in choices]
    counts = np.array([len(group) for group in groups])
    totals = np.array([group.sum() for group in groups])
    sample = rng.integers(len(groups), size=(4000, len(groups)))
    bootstrap = totals[sample].sum(axis=1) / counts[sample].sum(axis=1)
    return [float(x) for x in np.quantile(bootstrap, [0.025, 0.975])]


def paired_ids(encodec, facodec, protocol):
    en_info, en = encodec
    fa_info, fa = facodec
    if en.keys() != fa.keys():
        raise ValueError("codec comparison must score the same utterances")
    shared = ("archive_sha256", "split", "context_ms", "normalization", "systems",
              "evaluation_config", "metrics_weights_sha256")
    for key in shared:
        if en_info[key] != fa_info[key]:
            raise ValueError(f"codec comparison must use the same {key}")
    if en_info["protocol"] != protocol or fa_info["protocol"] != protocol:
        raise ValueError("codec comparison must use the requested protocol")
    if any(en[uid]["speaker"] != fa[uid]["speaker"] for uid in en):
        raise ValueError("paired utterances have different speaker IDs")
    if protocol == "block":
        if en_info["forecast_ms"] != fa_info["forecast_ms"]:
            raise ValueError("matched-block comparison must forecast the same duration")
        if any(en[uid]["samples_scored"] != fa[uid]["samples_scored"] for uid in en):
            raise ValueError("matched-block comparison scored different sample intervals")
    return sorted(en)


def build_comparison(run, protocol):
    compared = {codec: read_results(run, codec, protocol) for codec in CODECS}
    _, en = compared["encodec"]
    _, fa = compared["facodec"]
    ids = paired_ids(compared["encodec"], compared["facodec"], protocol)
    out = run / "analysis"
    out.mkdir(exist_ok=True)
    lines = [f"# {protocol} evaluation", "", f"Paired utterances: {len(ids)}", "",
             "| Codec | System | STOI mean ± SD | PESQ-WB mean ± SD | DNSMOS OVR mean ± SD |",
             "|---|---|---:|---:|---:|"]
    with (out / f"{protocol}_scores.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["codec", "id", "speaker", "system", "samples_scored", *METRICS])
        for codec, (info, data) in compared.items():
            for system in info["systems"]:
                summary = info["statistics"][system]
                values = " | ".join(
                    f"{summary[m]['mean']:.4f} ± {summary[m]['sd']:.4f}" if summary[m]["sd"] is not None
                    else f"{summary[m]['mean']:.4f}" for m in METRICS
                )
                lines.append(f"| {codec} | {system} | {values} |")
                for uid in ids:
                    row = data[uid]
                    writer.writerow([codec, uid, row["speaker"], system, row["samples_scored"],
                                     *(row["scores"][system][m] for m in METRICS)])
    effects = {}
    speakers = np.array([en[uid]["speaker"] for uid in ids])
    speaker_masks = {speaker: speakers == speaker for speaker in np.unique(speakers)}
    for label, a, b, sa, sb in [
        ("facodec_lm_minus_encodec_lm", fa, en, "lm", "lm"),
        ("encodec_lm_minus_repeat", en, en, "lm", "repeat"),
        ("facodec_lm_minus_repeat", fa, fa, "lm", "repeat"),
        ("encodec_oracle_minus_lm", en, en, "oracle", "lm"),
        ("facodec_oracle_minus_lm", fa, fa, "oracle", "lm"),
    ]:
        effects[label] = {}
        for metric in METRICS:
            diffs = np.array([a[uid]["scores"][sa][metric] - b[uid]["scores"][sb][metric] for uid in ids])
            effects[label][metric] = {"mean_delta": float(diffs.mean()),
                                      "cluster_bootstrap_95pct": cluster_interval(diffs, speakers),
                                      "speaker_means": {speaker: float(diffs[mask].mean())
                                                        for speaker, mask in speaker_masks.items()}}
    lines.extend(["", "| Contrast | Metric | Mean delta | Speaker-cluster bootstrap 95% interval |",
                  "|---|---|---:|---:|"])
    for label, values in effects.items():
        for metric, entry in values.items():
            lo, hi = entry["cluster_bootstrap_95pct"]
            lines.append(f"| {label} | {metric} | {entry['mean_delta']:.4f} | [{lo:.4f}, {hi:.4f}] |")

    if protocol == "block":
        plot = out / "block_speaker_effects.png"
        plot_speaker_effects(effects, {speaker: int(mask.sum()) for speaker, mask in speaker_masks.items()}, plot)
        lines.extend(["", f"![Paired score differences by speaker]({plot.name})", "",
                      "Diamonds show pooled means and bars show 95% speaker-cluster bootstrap intervals. "
                      "Numbers next to speakers count scored utterances."])

    agreement = {codec: info.get("token_agreement") for codec, (info, _) in compared.items()}
    if any(agreement.values()):
        lines.extend(["", "## Target token agreement", "",
                      "Matches against each codec's own rolling-oracle IDs. First and last refer "
                      "to horizons within a scored window. The codebooks differ across codecs.", "",
                      "| Codec | System | Utterances | Windows | Overall | First frame | Last frame |",
                      "|---|---|---:|---:|---:|---:|---:|"])
        for codec, values in agreement.items():
            if values:
                for system, matrix in values["match_fraction"].items():
                    scores = np.array(matrix)
                    lines.append(f'| {codec} | {system} | {values["utterances"]} | {values["windows"]} '
                                 f'| {scores.mean():.2%} | {scores[0].mean():.2%} | {scores[-1].mean():.2%} |')

    if protocol == "native":
        en_info, _ = compared["encodec"]
        fa_info, _ = compared["facodec"]
        lines.extend(["", "## Published reference values and descriptive differences", "",
                      f"Local EnCodec uses a {en_info['forecast_ms']:.3f} ms forecast and "
                      f"{en_info['context_ms']} ms of observed history. The published Table 4 reports "
                      "a 20 ms EnCodec unit and gives no separate history duration for that row. "
                      f"Local FACodec uses a {fa_info['forecast_ms']:.3f} ms forecast and "
                      f"{fa_info['context_ms']} ms of history. The paper's main FACodec setting "
                      "uses 80 frames at 12.5 ms. Deltas describe benchmarks with different "
                      "training targets, budgets, synthesis boundaries, or metric settings. "
                      "[Published Sections 4 and 5](https://pnlwang.github.io/papers/WYW.csl26.pdf)", "",
                      "| Codec | Published row | Paper STOI / PESQ / DNSMOS | Local scores | Local minus paper |",
                      "|---|---|---|---|---|"])
        for codec, (info, _) in compared.items():
            for name, values in PAPER[codec].items():
                system = ("full_oracle" if "full_oracle" in info["systems"] else "oracle") if "oracle" in name else "lm"
                local = [info["statistics"][system][metric]["mean"] for metric in METRICS]
                delta = [computed - value for computed, value in zip(local, values)]
                published = " / ".join(f"{value:.3f}" for value in values)
                measured = " / ".join(f"{value:.4f}" for value in local)
                text = " / ".join(f"{value:+.4f}" for value in delta)
                lines.append(f"| {codec} | {name} | {published} | {measured} | {text} |")
    (out / f"{protocol}_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(out / f"{protocol}_effects.json", effects)
    case_ids = {}
    if len(ids) >= 4:
        # Take comparable extremes based on reliability gain over codec token persistence.
        for codec, (_, data) in compared.items():
            order = sorted(ids, key=lambda uid: data[uid]["scores"]["lm"]["stoi"] -
                           data[uid]["scores"]["repeat"]["stoi"])
            case_ids[codec] = {"lowest_lm_stoi_gain": order[0],
                               "highest_lm_stoi_gain": order[-1]}
        write_json(out / f"{protocol}_cases.json", case_ids)


def plot_speaker_effects(effects, speaker_counts, path):
    comparisons = (
        ("encodec_lm_minus_repeat", "EnCodec LM − repeat", "#285a91"),
        ("facodec_lm_minus_repeat", "FACodec LM − repeat", "#ad461f"),
        ("facodec_lm_minus_encodec_lm", "FACodec LM − EnCodec LM", "#427958"),
    )
    speakers = list(speaker_counts)
    positions = np.arange(len(speakers) + 1)
    labels = ["All utterances", *(f"{speaker} ({speaker_counts[speaker]})" for speaker in speakers)]
    figure, axes = plt.subplots(1, 3, sharey=True, figsize=(10.3, 2.1 + .27 * len(speakers)),
                               layout="constrained")
    for axis, metric, title in zip(axes, METRICS, ("STOI", "PESQ-WB", "DNSMOS OVR")):
        axis.set_title(title)
        axis.axvline(0, color="#777777", linewidth=.8)
        axis.grid(axis="y", alpha=.16)
        axis.locator_params(axis="x", nbins=5)
        for (key, label, color), offset in zip(comparisons, (-.19, 0, .19)):
            entry = effects[key][metric]
            lo, hi = entry["cluster_bootstrap_95pct"]
            axis.hlines(offset, lo, hi, color=color, linewidth=1.3)
            axis.scatter(entry["mean_delta"], offset, color=color, marker="D", s=23)
            axis.scatter([entry["speaker_means"][speaker] for speaker in speakers],
                         positions[1:] + offset, color=color, s=17, label=label)
        axis.set_xlabel("Mean paired difference")
    axes[0].set_yticks(positions, labels)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False, fontsize=8)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_training(run):
    output = run / "analysis"
    output.mkdir(exist_ok=True)
    figure, ax = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    colors = {"encodec": "#285a91", "facodec": "#ad461f"}
    for codec in CODECS:
        rows = load_json(run / codec / "history.json")
        epochs = [row["epoch"] for row in rows]
        for index, name in enumerate(("loss", "accuracy")):
            for split, style in (("train", "--"), ("val", "-")):
                ax[index].plot(epochs, [row[f"{split}_{name}"] for row in rows], style,
                               label=f"{codec} {split}", color=colors[codec], linewidth=1.5)
    for axis, ylabel in zip(ax, ("Cross-entropy per code (nats)", "Top-1 code accuracy")):
        axis.set(xlabel="Epoch", ylabel=ylabel)
        axis.grid(alpha=0.18)
        axis.legend(fontsize=8, frameon=False)
    figure.savefig(output / "training_curves.png", dpi=190)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--protocol", choices=("block", "native", "train"), default="block")
    args = parser.parse_args()
    if args.protocol == "train":
        plot_training(args.run)
    else:
        build_comparison(args.run, args.protocol)
