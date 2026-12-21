"""Standalone verification script for the public provenance & verification bundle.

Runs directly inside `reproduction_bundle/` using ONLY bundled files (zero external
repository or raw episode dependencies). Verifies:
  1. SHA-256 integrity of all 18 bundled files (17 verbatim sealed artefacts +
     1 public scientific protocol extract `protocol_specification_public.md`).
  2. Audit receipt (`audit.json`: PASS, 704/704 episodes, max discrepancy < 1e-12 m).
  3. Primary confirmatory endpoint (+50.000 pp, 41/18/5) from `aggregated_outputs/primary.csv`.
  4. Exploratory 74-contrast ledger and 704-row mission ledger counts.
"""
from __future__ import annotations

import csv
import hashlib
import json
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent

EXPECTED_SHA256 = {
    "protocol_specification_public.md": "0E6A061AA3A651B50A26C185197D8C10A70B473B23F231C445F742C287F4596C",
    "seal.json": "7273D91D5975FAF05E190BEBAF1DC6866D3D540331C2E1D1E9612CEED2D264A4",
    "audit.json": "76970151AEF39E461D769D1174CA7954ABB21082B34452AAACF99C4397B2C722",
    "oracle.json": "E80ADD39AA631B73247067B683BC2BC722BB097278A86C023649163166CC0A23",
    "preflight.json": "10B5D0FF509B51C822FFCA87CF12D2A9405BE55AF22E55592E49AE8FC8912C98",
    "analyze.py": "2B4459847B14E98D764B34EA23F0947BBA7DC238E7C19B91EB211E9267510B16",
    "finalize_summary.py": "B589D20CF5CC5119979416899F16596C5834199AF43D4807C7493C85D45AB19A",
    "geometry.py": "FE48FC7E92E2A5FD2F048C3FBFC838D1622D717AE420AF2927D0DAD30F389EE5",
    "aggregated_outputs/summary.json": "5E1B35698E9DE7A64F9391CB4A7D67E6E6DC23DAB67495D5FC3915568FFC0B56",
    "aggregated_outputs/primary.csv": "5974B9BA5C5951E31D4594AE8838CE6C1371E1F196AFE489E43BE475D6B09E71",
    "aggregated_outputs/exploratory.csv": "48D28AA5107DDA1A76C448B9B104F82D14B019CEDA63101764D4086734764BCD",
    "aggregated_outputs/missions.csv": "855D163CA6614D35F15BFC1D96E638839C0115AE9F683C0A710CD7967AE84DAB",
    "aggregated_outputs/propagation.csv": "D1D897A857221B7D7A1985FF3CA278D2079CDEC1286414C3488463C23786D267",
    "aggregated_outputs/chain_counts.json": "DC1A155DF87B47F990F99BE093FF48CD85B153E61B0880C717231A65D58B0B8C",
    "aggregated_outputs/reference.csv": "A30FCD2031FCD8DCB851EE5A8C43FACF72E8805AF237EE75E815AA20A79060D3",
    "aggregated_outputs/curves.csv": "A9B199106B2F50710950936173AE0E0202F9CCFAE40851852118A3877F2CB28A",
    "aggregated_outputs/grey_minus_warm.csv": "CE876B43A3109245C5684F1A659D0FF2EFEDED5783147B4A1458AE1EB5D2D352",
    "aggregated_outputs/unidentified.json": "25D28D865EA2B92409AD93B6245F159CB24095D2C51D85BD72E4A6CD48844676",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def main() -> None:
    # 1. Verify all 18 archived SHA-256 digests
    for rel, expected in EXPECTED_SHA256.items():
        p = HERE / rel
        assert p.exists(), f"Missing bundled file: {rel}"
        actual = sha256_file(p)
        assert actual == expected, f"SHA-256 mismatch for {rel}: {actual} != {expected}"
    print(f"SHA256_CHECK: {len(EXPECTED_SHA256)}/{len(EXPECTED_SHA256)} PASS")

    # 2. Verify audit receipt
    audit = json.loads((HERE / "audit.json").read_text(encoding="utf-8"))
    assert audit["status"] == "PASS"
    assert audit["complete"] == 704
    assert float(audit["max_clearance_discrepancy_m"]) < 1e-12
    print(
        f"AUDIT_RECEIPT: status={audit['status']}, complete={audit['complete']}, "
        f"max_clearance_discrepancy_m={audit['max_clearance_discrepancy_m']:.3e}"
    )

    # 3. Independently recompute primary estimand & exact two-sided sign test
    with (HERE / "aggregated_outputs" / "primary.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 64
    xs = [float(r["X"]) for r in rows]
    ms = [float(r["M"]) for r in rows]
    cs = [float(r["C"]) for r in rows]
    delta = sum(xs) / len(xs)
    pos = sum(1 for x in xs if x > 0)
    neg = sum(1 for x in xs if x < 0)
    ties = sum(1 for x in xs if x == 0)
    n_nz = pos + neg
    k_min = min(pos, neg)
    p_sign = min(1.0, 2.0 * sum(comb(n_nz, k) for k in range(k_min + 1)) / (2 ** n_nz))
    assert abs(delta - 0.50) < 1e-12
    assert (pos, ties, neg) == (41, 18, 5)
    print(
        f"PRIMARY_CHECK: M_mean={sum(ms)/len(ms)*100:.3f}%, C_mean={sum(cs)/len(cs)*100:.3f}%, "
        f"Delta={delta*100:+.3f} pp, (+/0/-)=({pos}/{ties}/{neg}), sign_p={p_sign:.6e}"
    )

    # 4. Verify exploratory (74 rows) & missions (704 rows) ledgers
    with (HERE / "aggregated_outputs" / "exploratory.csv").open(encoding="utf-8") as f:
        exp_rows = list(csv.DictReader(f))
    with (HERE / "aggregated_outputs" / "missions.csv").open(encoding="utf-8") as f:
        mis_rows = list(csv.DictReader(f))
    assert len(exp_rows) == 74
    assert len(mis_rows) == 704
    print(f"LEDGER_COUNTS: exploratory={len(exp_rows)}, missions={len(mis_rows)} PASS")
    print("BUNDLE_VERIFICATION_PASS")


if __name__ == "__main__":
    main()
