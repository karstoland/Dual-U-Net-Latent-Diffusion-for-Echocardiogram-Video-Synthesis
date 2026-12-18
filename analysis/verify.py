"""Check the release file list, byte integrity and selected paper results. Run with python -B."""

import hashlib
from pathlib import Path

from reproduce import ROOT, calculate, read, screening_correlations


def require(ok, what):
    if not ok:
        raise SystemExit(f"Check failed: {what}")


def verify_files():
    expected = {}
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        sha, name = line.split("  ", 1)
        require(name not in expected and not Path(name).is_absolute() and ".." not in Path(name).parts, name)
        expected[name] = sha
    for name, sha in expected.items():
        path = ROOT / name
        require(path.is_file() and not path.is_symlink(), name)
        require(hashlib.sha256(path.read_bytes()).hexdigest() == sha, name)
    extras = []
    for path in ROOT.rglob("*"):
        rel = path.relative_to(ROOT)
        if rel.parts[0] == ".git":
            continue
        if path.is_symlink() or (path.is_file() and rel.as_posix() not in expected and rel.as_posix() != "SHA256SUMS"):
            extras.append(rel.as_posix())
    require(not extras, f"{len(extras)} extra files or links. Use a clean copy for release verification.")
    print(f"Verified {len(expected)} files against SHA256SUMS.")


def verify_results():
    for path, size in [("pilot_results/runs.csv", 5), ("small_results_guidance/runs.csv", 126),
                       ("results/full_scale/runs.csv", 30), ("results/reconstruction.csv", 28),
                       ("results/low_ef_groups.csv", 6)]:
        require(len(read(path)) == size, path)
    t = calculate()
    rows = t["screen"][1]
    rho = screening_correlations(rows)
    require({name: round(value, 2) for name, value in rho.items()} == {
        "mixed MAE": 0.02, "EF fidelity MAE": 0.33,
        "fraction with >=3 estimated cycles": -0.62,
    }, "screening rank correlations")
    for protocol, lo, hi in [("mixed", 4.21, 4.31), ("synthetic", 6.28, 8.26)]:
        v = [r[2] for r in rows if r[1] == protocol]
        require(len(v) == 26 and round(min(v), 2) == lo and round(max(v), 2) == hi, protocol)
    require(sum(r[7] < 0 for r in rows if r[1] == "mixed") == 4, "low-EF mixed contrasts")
    for r, avg in zip(t["paired_generators"][1], (7.33, 6.60, 7.07, 7.55)):
        require(round(r[4], 2) == avg, r[0])
    low = [round(r[3], 2) for r in t["guidance"][1] if r[1] == "syn_mae_eflt40"]
    require(low == [12.88, 12.71], "guidance")
    for scale, ref, recon in [("small", 5.64, 5.99), ("large", 4.36, 4.44)]:
        r = next(x for x in t["reconstruction"][1] if x[:4] == [scale, "baseline", "subset", "mae"])
        require((round(r[4], 2), round(r[5], 2)) == (ref, recon), scale)
    full = {tuple(r[:2]): r for r in t["full_scale"][1]}
    for field, *expected in [("test_mae", 4.18, 4.30, 4.28, -0.02, 0.29), ("syn_mae", 4.36, 6.18, 5.19, -1.00, 1.03),
                             ("syn_mae_eflt40", 8.56, 10.06, 11.12, 1.06, 2.53)]:
        base, other = full["baseline", field], full["diff_no_min_snr", field]
        require([round(x, 2) for x in (base[2], base[5], other[5], *other[8:])] == expected, f"full scale {field}")
    bins = t["full_scale_bins"][1]
    require(sum(r[1] for r in bins) == 1237, "number of test videos")
    require([round(r[5], 2) for r in bins] == [1.06, -0.54, -1.49, -1.77], "EF range differences")
    require(round(bins[2][-1], 2) == -0.98, "55 to below 70 contribution")
    require(abs(sum(r[-1] for r in bins) - full["diff_no_min_snr", "syn_mae"][8]) < 1e-9,
            "weighted differences must recover overall MAE difference")
    for k, row in full.items():
        if k[1] == "fid_mae" and k[0] == "diff_no_min_snr":
            require([round(x, 2) for x in row[8:]] == [-1.07, 0.31], "EF fidelity difference")
    print("Verified counts and selected screening, replication, guidance, reconstruction and full-scale estimates.")


if __name__ == "__main__":
    verify_files()
    verify_results()
