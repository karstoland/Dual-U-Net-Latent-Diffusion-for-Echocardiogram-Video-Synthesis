"""Recalculate aggregate comparisons without patient data, downloads or ML dependencies."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import correlation, mean, stdev
from math import sqrt

ROOT = Path(__file__).resolve().parents[1]
T95 = {2: 12.706, 3: 4.303, 5: 2.776}  # keys are sample counts, degrees of freedom = n - 1
DESIGNS = ("baseline", "diff_no_min_snr", "loss_kl_1e-5", "loss_fan")
FULL_DESIGNS = ("baseline", "diff_no_min_snr")  # two generators each at full scale
GUIDANCE = {"baseline": "samp_guid_1.5", "diff_no_min_snr": "nosnr_guid_1.5"}
PROTOCOLS = {"mixed": ("test", "real_only"), "synthetic": ("syn", "real_subset")}  # column prefix, reference


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def group(rows):
    result = defaultdict(dict)
    for row in rows:
        key = (row["variant"], int(float(row.get("gseed") or 0)))
        seed = int(row["rseed"])
        if seed in result[key]:
            raise ValueError(f"Duplicate run {key} {seed}")
        result[key][seed] = row
    return result


def series(grouped, name, field, generator=0):
    return {s: float(row[field]) for s, row in grouped[name, generator].items() if row[field]}


def average(x):
    return mean(x.values())


def contrast(a, b):
    if a.keys() != b.keys() or len(a) not in T95:
        raise ValueError("A paired contrast requires the same two, three or five seeds")
    d = [a[k] - b[k] for k in sorted(a)]
    return mean(d), T95[len(d)] * stdev(d) / sqrt(len(d))


def by_generator(data, name, field):
    return {g: average(series(data, name, field, g)) for v, g in sorted(data) if v == name}


def regressor_contrasts(data, name, protocol, generator=0):
    """MAE, SD and low-EF MAE of one training set, then its differences from real data and the baseline."""
    prefix, ref = PROTOCOLS[protocol]
    a = series(data, name, prefix + "_mae", generator)
    low = series(data, name, prefix + "_mae_eflt40", generator)
    return [average(a), stdev(a.values()), average(low), *contrast(a, series(data, ref, prefix + "_mae")),
            *contrast(low, series(data, ref, prefix + "_mae_eflt40")),
            *contrast(a, series(data, "baseline", prefix + "_mae", generator))]


def full_scale_reference(full, field):
    """Value on real videos that a full-scale measure is compared with, or None."""
    if field == "fid_bias_eflt40":  # the regressor that reads the generated videos (seed 0), on real test videos
        return float(full["real_only", 0][0]["test_bias_eflt40"])
    ref = {"test": "real_only", "syn": "real_subset"}.get(field.split("_")[0])
    return average(series(full, ref, field)) if ref else None


# Aggregate TEST counts in ascending EF ranges, fixed for all regressors (Section S4.1).
BINS = {"eflt40": 156, "ef40_55": 230, "ef55_70": 815, "efge70": 36}


def full_scale_bins(full):
    """Decompose the synthetic-only MAE contrast by EF range, retaining seed pairing."""
    expected = {(name, g) for name in FULL_DESIGNS for g in (0, 1)} | {("real_only", 0), ("real_subset", 0)}
    if set(full) != expected or any(set(block) != set(range(5)) for block in full.values()):
        raise ValueError("Expected two generators per design and five regressors per training set")
    total = sum(BINS.values())
    out = []
    for band, count in BINS.items():
        field = "syn_mae_" + band
        baseline, unweighted = (by_generator(full, design, field) for design in FULL_DESIGNS)
        difference, width = contrast(unweighted, baseline)
        out.append([band, count, full_scale_reference(full, field), average(baseline), average(unweighted),
                    difference, width, count * difference / total])
    return (["ef_range", "test_videos", "real_subset", "baseline", "unweighted", "delta_base", "ci_base",
             "contribution_to_overall_delta"], out)


def screening_correlations(rows):
    """Rank unrounded means across 26 designs. Each design contributes once."""
    mixed = {row[0]: row[2] for row in rows if row[1] == "mixed"}
    synthetic = {row[0]: row for row in rows if row[1] == "synthetic"}
    if mixed.keys() != synthetic.keys() or len(mixed) != 26 or len(rows) != 52:
        raise ValueError("Expected both protocols for each screening design")
    names = sorted(mixed)
    target = [synthetic[name][2] for name in names]
    measures = {
        "mixed MAE": [mixed[name] for name in names],
        "EF fidelity MAE": [synthetic[name][-2] for name in names],
        "fraction with >=3 estimated cycles": [synthetic[name][-1] for name in names],
    }
    return {name: correlation(target, values, method="ranked") for name, values in measures.items()}


def calculate():
    small = group(read("small_results_guidance/runs.csv"))
    full = group(read("results/full_scale/runs.csv"))
    tables = {"full_scale_bins": full_scale_bins(full)}
    screen = []
    for variant, gseed in small:
        if gseed or variant in ("real_only", "real_subset") or variant in GUIDANCE.values():
            continue
        for protocol in PROTOCOLS:
            screen.append([variant, protocol, *regressor_contrasts(small, variant, protocol),
                           average(series(small, variant, "fid_mae")),
                           average(series(small, variant, "frac_ge_cycles"))])
    tables["screen"] = (["variant", "protocol", "mae", "sd", "low_mae", "delta_real", "ci_real",
                         "delta_low_real", "ci_low_real", "delta_base", "ci_base", "fid_mae", "fraction_ge3"], screen)

    base = by_generator(small, "baseline", "syn_mae")
    repeated = []
    for variant in DESIGNS:
        a = by_generator(small, variant, "syn_mae")
        repeated.append([variant, *a.values(), average(a), stdev(a.values()), *contrast(a, base)])
    tables["paired_generators"] = (["variant", "seed0", "seed1", "seed2", "mae", "sd", "delta_base", "ci_base"], repeated)

    guidance = []
    for name, lower in GUIDANCE.items():
        for field in ("syn_mae", "syn_mae_eflt40", "syn_bias_eflt40", "test_mae",
                      "test_mae_eflt40", "fid_mae", "frac_ge_cycles"):
            a = by_generator(small, name, field)
            b = by_generator(small, lower, field)
            guidance.append([name, field, average(a), average(b), *contrast(b, a)])
    tables["guidance"] = (["variant", "metric", "g2", "g1_5", "delta", "ci"], guidance)

    groups = defaultdict(dict)
    for row in read("results/reconstruction.csv"):
        groups[row["scale"], row["vae"], row["pool"]][int(row["rseed"])] = row
    recon = []
    for (scale, vae, pool), vals in groups.items():
        data = full if scale == "large" else small
        ref, prefix = ("real_only", "test_") if pool == "full" else ("real_subset", "syn_")
        for field, metric in (("mae", "mae"), ("low_mae", "mae_eflt40"), ("low_bias", "bias_eflt40")):
            a = {s: float(v[field]) for s, v in vals.items()}
            b = series(data, ref, prefix + metric)
            recon.append([scale, vae, pool, field, average(b), average(a), *contrast(a, b)])
    tables["reconstruction"] = (["scale", "vae", "pool", "metric", "real", "reconstructed", "delta", "ci"], recon)

    # The generators differ in their inputs from the paired real and reconstructed sets.
    comparisons = []
    for scale, data, names in (("small", small, DESIGNS), ("large", full, FULL_DESIGNS)):
        for name in names:
            vae = "baseline" if name == "diff_no_min_snr" else name
            recon_mae = {s: float(v["mae"]) for s, v in groups[scale, vae, "subset"].items()}
            synthetic = series(data, name, "syn_mae")
            real = series(data, "real_subset", "syn_mae")
            comparisons.append([scale, name, *contrast(recon_mae, real), *contrast(synthetic, recon_mae),
                                *contrast(synthetic, real)])
    tables["downstream"] = (["scale", "variant", "recon_minus_real", "ci1", "synthetic_minus_recon",
                             "ci2", "synthetic_minus_real", "ci3"], comparisons)

    # Full scale: each generator counts once, so these intervals rest on two generators.
    full_scale = []
    for name in FULL_DESIGNS:
        for field in ("test_mae", "test_mae_eflt40", "syn_mae", "syn_mae_eflt40", "syn_bias_eflt40",
                      "fid_mae", "fid_bias_eflt40", "frac_ge_cycles"):
            a = by_generator(full, name, field)
            ref = full_scale_reference(full, field)
            paired = ref is not None and not field.startswith("fid_")
            full_scale.append([name, field, ref, *a.values(), average(a),
                               *(contrast(a, dict.fromkeys(a, ref)) if paired else (None, None)),
                               *contrast(a, by_generator(full, "baseline", field))])
    tables["full_scale"] = (["variant", "metric", "real", "seed0", "seed1", "mean", "delta_real", "ci_real",
                             "delta_base", "ci_base"], full_scale)

    # The same runs by regressor seed. These intervals leave out the variation between generators.
    per_generator = []
    for name in FULL_DESIGNS:
        for g in (0, 1):
            for protocol, (prefix, _) in PROTOCOLS.items():
                low = prefix + "_mae_eflt40"
                per_generator.append([name, g, protocol, *regressor_contrasts(full, name, protocol, g),
                                      *contrast(series(full, name, low, g), series(full, "baseline", low, g))])
    tables["full_scale_generators"] = (["variant", "gseed", "protocol", "mae", "sd", "low_mae", "delta_real",
                                        "ci_real", "delta_low_real", "ci_low_real", "delta_base", "ci_base",
                                        "delta_low_base", "ci_low_base"], per_generator)
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New directory for the eight comparison CSVs")
    args = parser.parse_args()
    tables = calculate()
    mixed = [row[2] for row in tables["screen"][1] if row[1] == "mixed"]
    print(f"{len(mixed)} designs, mixed MAE {min(mixed):.2f} to {max(mixed):.2f}")
    for field, rho in screening_correlations(tables["screen"][1]).items():
        print(f"Spearman rho, synthetic-only MAE vs {field}: {rho:+.2f}")
    for name, *_, mae, sd, delta, ci in tables["paired_generators"][1]:
        print(f"{name:18s} synthetic MAE {mae:.2f}, SD {sd:.2f}, difference {delta:+.2f} +/- {ci:.2f}")
    print("Full scale, two generators per configuration")
    for name, field, real, _, _, mae, *_, delta, ci in tables["full_scale"][1]:
        if field in ("test_mae", "syn_mae", "syn_mae_eflt40"):
            protocol = {"test_mae": "mixed", "syn_mae": "synthetic only",
                        "syn_mae_eflt40": "synthetic only, EF <40%"}[field]
            comparison = f"vs real {mae-real:+.2f}"
            if name != "baseline":
                comparison += f", vs baseline {delta:+.2f} +/- {ci:.2f} (95% half-width)"
            print(f"{name:18s} {protocol} MAE {mae:.2f}, real {real:.2f}, {comparison}")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        for name, (header, rows) in tables.items():
            with (args.out / (name + ".csv")).open("x", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(header)
                writer.writerows(rows)


if __name__ == "__main__":
    main()
