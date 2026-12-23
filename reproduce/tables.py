"""Generate LaTeX tabular fragments for computed rows of Tables III-VI."""
import argparse
import json
from pathlib import Path
from statistics import mean

GROUPS = {
    "Final recipe": ["mimir_stable", "ablation/final_recipe_seed1"],
    "w/o swapped roles": [f"ablation/no_swapped_roles_seed{i}" for i in (0, 1)],
    "w/o regularisers": [f"ablation/no_regularisers_seed{i}" for i in (0, 1, 2)],
    "Quadrant sampling": [f"ablation/quadrant_sampling_seed{i}" for i in (0, 2)],
    "w/o locality bias": ["ablation/no_locality_bias_seed0"],
}


def tabular(title, cols, rows, fmt):
    print("%", title)
    print(r"\begin{tabular}{l" + "r" * len(fmt) + "}")
    print(cols + r" \\")
    for label, values in rows:
        print(
            label,
            "&",
            " & ".join(
                "--" if x is None else format(x, f".{n}f") for x, n in zip(values, fmt)
            ),
            r"\\",
        )
    print(r"\end{tabular}")


def generate(root):
    def load(dataset, run="mimir_stable"):
        path = root / run / dataset / "results.json"
        return json.loads(path.read_text()) if path.exists() else {}

    an = []
    for run, key, label in [
        ("mimir_stable", "affine", "Affine"),
        ("mimir_stable", "mimir", "MIMIR"),
        ("mimir_stable_crossstain", "mimir", "Cross-stain"),
    ]:
        data = load("anhir", run)
        if data:
            t = data["overall"][key]
            an.append(
                (
                    label,
                    [
                        1000 * t["MMrTRE"],
                        1000 * t["AMrTRE"],
                        1000 * t["AMxrTRE"],
                        t["robustness"],
                    ],
                )
            )
    if an:
        tabular(
            "III, relative errors times 1000",
            "Model & MMrTRE & AMrTRE & AMxrTRE & Robustness",
            an,
            [1, 1, 0, 3],
        )
    labels = {
        "affine": "Affine",
        "prior": "MIMIR",
        "plain": "w/o stack prior",
        "valis": "VALIS",
    }

    def errors(d):
        return [d[x]["mean"] for x in ("TRE1", "ATRE1")] if d else [None, None]

    if load("prostate") or load("liver"):
        rows = [
            (labels[k], errors(load("prostate").get(k)) + errors(load("liver").get(k)))
            for k in ["affine", "plain", "prior"]
        ]
        tabular(
            "IV, all landmarks, micrometres",
            "Model & Prostate TRE & ATRE & Liver TRE & ATRE",
            rows,
            [1] * 4,
        )
    for dataset in ["crc1", "prostate", "liver"]:
        rows = []
        for k, r in load(dataset).items():
            if k == "unregistered":
                rows.append(("Unregistered", [r["ncc_median"], None, None, None, None]))
                continue
            acc = (
                [r["ncc_median"], None]
                if dataset == "crc1"
                else errors(r.get("shared", r))
            )
            rows.append(
                (
                    labels[k],
                    acc + [100 * (r["link_aniso"] - 1), r["aniso"], r["folds_max"]],
                )
            )
        if rows:
            tabular(
                "V, " + dataset,
                "Model & Accuracy & ATRE & Shape & Stack & Folds",
                rows,
                [3 if dataset == "crc1" else 1, 1, 1, 2, 2],
            )

    def row(run, key):
        c = load("crc1", run).get(key, {})
        p = load("prostate", run).get(key, {})
        l = load("liver", run).get(key, {})
        a = load("anhir", run).get("overall", {}).get("mimir", {})
        return [
            c.get("ncc_median"),
            *errors(p.get("shared")),
            p.get("aniso"),
            errors(l)[0],
            a.get("MMrTRE") if key == "prior" else None,
        ]

    rows = []
    for name, runs, key in [
        ("MIMIR", ["mimir_stable"], "prior"),
        ("w/o stack prior", ["mimir_stable"], "plain"),
        ("One-way", ["one_way"], "prior"),
        ("Global only", ["global_only"], "prior"),
    ] + [(name, runs, "prior") for name, runs in GROUPS.items()]:
        values = [
            mean(col) if None not in col else None
            for col in zip(*(row(r, key) for r in runs))
        ]
        if any(v is not None for v in values):
            rows.append((name, values))
    if rows:
        tabular(
            "VI, complete seed groups only",
            "Model & NCC & TRE & ATRE & Stack & Liver TRE & MMrTRE",
            rows,
            [3, 1, 0, 2, 1, 4],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    generate(p.parse_args().root)
