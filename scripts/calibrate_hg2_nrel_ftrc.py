#!/usr/bin/env python3
"""Extract LG INR18650HG2 fractional thermal runaway calorimetry (FTRC) from NREL BFD v2
and audit/derive HG2-specific cell casing, total enthalpy, solid/ejecta heat split, and gas yield.

Follows repository rules:
- Raw workbook in `data/experiments/nrel-battery-failure-databank-v2/raw/` is read-only.
- Reserves 1 of the 4 HG2 runs (`ESRF18_Oct_Run104`, latest test date 43766) as a held-out check
  BEFORE computing fit statistics on the 3 primary Oct-2018 runs (`Run103`, `Run105`, `Run106`).
- Separates what FTRC directly identifies (150 um steel can without bottom vent, 45.48 g pre-test mass,
  total runaway enthalpy, cell-body vs vented enthalpy fraction, unrecovered gas/vapor mass, event duration)
  from what S-FTRC cannot identify alone (adiabatic HWS R1 Arrhenius onset slope, since ~950 W cartridge
  heaters drive trigger externally).
"""
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import xml.etree.ElementTree as ET
import zipfile


ROOT = Path(__file__).resolve().parents[1]
XLSX_REL = "data/experiments/nrel-battery-failure-databank-v2/raw/BatteryFailureDatabankV2.xlsx"
COMPONENT_OUT = ROOT / "examples/battery-models/lg-inr18650hg2-ftrc-runaway-v1.json"
AUDIT_OUT = ROOT / "data/calibration/hg2-nrel-ftrc-20261121-r1/report.json"

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def col_idx(cell_ref: str) -> int:
    letters = re.match(r"[A-Z]+", cell_ref).group(0)
    n = 0
    for ch in letters:
        n = n * 26 + (ord(ch) - 64)
    return n - 1


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_sheet_rows(z: zipfile.ZipFile, sst: list[str], sheet_xml_path: str) -> list[list]:
    ws = ET.fromstring(z.read(sheet_xml_path))
    rows = []
    for r in ws.findall(".//m:sheetData/m:row", NS):
        row = {}
        for c in r.findall("m:c", NS):
            idx = col_idx(c.attrib["r"])
            t = c.attrib.get("t")
            v = c.find("m:v", NS)
            if v is None or v.text is None:
                val = None
            elif t == "s":
                val = sst[int(v.text)]
            elif t == "str":
                val = v.text
            else:
                try:
                    val = float(v.text)
                except ValueError:
                    val = v.text
            row[idx] = val
        if row:
            rows.append([row.get(i) for i in range(max(row) + 1)])
    return rows


def load_hg2_ftrc_records(xlsx_path: Path) -> tuple[dict, list[dict]]:
    with zipfile.ZipFile(xlsx_path) as z:
        sst = [
            "".join(t.text or "" for t in si.findall(".//m:t", NS))
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS)
        ]
        rels = {
            el.attrib["Id"]: el.attrib["Target"]
            for el in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        }
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        sheets = {
            s.attrib["name"]: "xl/"
            + rels[s.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]]
            for s in wb.findall(".//m:sheet", NS)
        }
        chars = parse_sheet_rows(z, sst, sheets["Cell-Characteristics"])
        char_headers = next(r for r in chars if r and len(r) > 1 and r[1] == "Cell-Description")
        hg2_meta = {}
        for r in chars:
            if r and len(r) > 1 and r[1] == "LG 18650-HG2":
                hg2_meta = {
                    str(char_headers[i]): r[i]
                    for i in range(min(len(char_headers), len(r)))
                    if char_headers[i] is not None and r[i] is not None
                }

        fcd = parse_sheet_rows(z, sst, sheets["Fractional-Calorimetry-Data"])
        headers = next(r for r in fcd if r and len(r) > 1 and r[1] == "Cell-Description")
        runs = []
        for r in fcd:
            if r and len(r) > 1 and r[1] == "LG 18650-HG2":
                rec = {
                    str(headers[i]): r[i]
                    for i in range(min(len(headers), len(r)))
                    if headers[i] is not None and r[i] is not None
                }
                runs.append(rec)
    runs.sort(key=lambda x: str(x["Test-ID"]))
    return hg2_meta, runs


def write_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".pending")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def main() -> None:
    xlsx_path = ROOT / XLSX_REL
    xlsx_sha = sha256(xlsx_path)
    meta, runs = load_hg2_ftrc_records(xlsx_path)
    if len(runs) != 4:
        raise RuntimeError(f"Expected 4 LG 18650-HG2 runs in BFD v2, found {len(runs)}")

    # Split BEFORE parameter derivation: Run103, Run105, Run106 (test date 43401) = fit;
    # Run104 (later test date 43766) = held-out check.
    fit_runs = [r for r in runs if r["Test-ID"] in ("ESRF18_Oct_Run103", "ESRF18_Oct_Run105", "ESRF18_Oct_Run106")]
    check_runs = [r for r in runs if r["Test-ID"] == "ESRF18_Oct_Run104"]

    def summarize(subset: list[dict]) -> dict:
        total_kj = [float(r["Corrected-Total-Energy-Yield-kJ"]) for r in subset]
        body_kj = [float(r["Energy-Fraction-Cell-Body-kJ"]) for r in subset]
        pos_kj = [float(r["Energy-Fraction-Positive-Ejecta-kJ"]) for r in subset]
        neg_kj = [float(r["Energy-Fraction-Negative-Ejecta-kJ"]) for r in subset]
        ejecta_kj = [p + n for p, n in zip(pos_kj, neg_kj)]
        mass_pre_g = [float(r["Pre-Test-Cell-Mass-g"]) for r in subset]
        unrec_g = [float(r["Post-Test-Mass-Unrecovered-g"]) for r in subset]
        ejected_g = [float(r["Mass-Ejected"]) for r in subset]
        duration_s = [float(r["Average-Event-Length-s"]) for r in subset]
        trigger_c = [float(r["Avg-Cell-Temp-At-Trigger-degC"]) for r in subset]
        return {
            "count": len(subset),
            "test_ids": [r["Test-ID"] for r in subset],
            "pre_test_mass_g_mean": statistics.mean(mass_pre_g),
            "corrected_total_energy_kj_mean": statistics.mean(total_kj),
            "corrected_total_energy_kj_min_max": [min(total_kj), max(total_kj)],
            "cell_body_energy_kj_mean": statistics.mean(body_kj),
            "ejecta_total_energy_kj_mean": statistics.mean(ejecta_kj),
            "cell_body_energy_fraction_mean": statistics.mean(b / t for b, t in zip(body_kj, total_kj)),
            "ejecta_energy_fraction_mean": statistics.mean(e / t for e, t in zip(ejecta_kj, total_kj)),
            "unrecovered_gas_vapor_mass_g_mean": statistics.mean(unrec_g),
            "unrecovered_gas_vapor_mass_g_min_max": [min(unrec_g), max(unrec_g)],
            "total_ejected_mass_g_mean": statistics.mean(ejected_g),
            "event_length_s_mean": statistics.mean(duration_s),
            "trigger_casing_temp_degc_mean": statistics.mean(trigger_c),
        }

    fit_stats = summarize(fit_runs)
    check_stats = summarize(check_runs)
    all_stats = summarize(runs)

    # Physical constitutive mapping for `battery-sim.battery` v1 (without ISC double-counting):
    # - Measured steel can thickness = 150 um (0.00015 m), Bottom-Vent = No.
    # - Contents cylinder inside 18x65 mm envelope: r = 8.85 mm, h = 64.7 mm -> V = 1.59199e-5 m3.
    # - Warm chamber volumetric capacity exp(15.201805) = 4.000e6 J/(m3 K) -> C_contents = 63.68 J/K.
    # - Measured unrecovered gas+vapor mass on fit split = 9.746 g:
    #   Decompose into 4.20 g volatile electrolyte (`initial_mass_kg = 0.0042`, boiling 400 K,
    #   vapor chemical heat = 4.20e-3 * 3.5e6 = 14.70 kJ, latent = 2.10 kJ) + 5.546 g R2 generated gas!
    # - Reactive electrode mass `mass_kg = 0.024` kg (24.0 g out of ~40.3 g jelly-roll contents;
    #   inert heat capacity check: 24g*900 + 4.2g*1800 = 29.16 J/K < 63.68 J/K -> +34.52 J/K positive inert capacity;
    #   pore volume check: 24g/2300 + 4.2g/1200 = 13.93 cm3 < 15.92 cm3 -> +1.99 cm3 free pore volume).
    # - Set `precursor_yield = 0.90` (matching full runaway participation at 100% SOC).
    #   Then R2 reacted mass = 0.90 * 24.0 g = 21.60 g -> `gas_yield = 5.546 / 21.60 = 0.25675`
    #   so total gas+vapor mass = 4.20 + 5.546 = 9.746 g (exact match to fit mean!).
    # - Energy balance at 100% SOC (`full_charge_energy_j = 40270.39 J` from 3.0 Ah * 3.7287 V):
    #   Target fit total energy (solid net of latent + vented fuel chemical) = 64.4445 kJ,
    #   with cell-body retained heat = 8.755 kJ and vented ejecta/gas heat = 55.690 kJ:
    #     E_vap_chem = 14.700 kJ -> required E_R2_gas_fuel = 55.690 - 14.700 = 40.990 kJ.
    #     Required gross in-cell R2 heat before evaporation = 8.755 + 2.100 = 10.855 kJ.
    #     Total R2 released energy `E_R2 = 10.855 + 40.990 = 51.845 kJ`.
    #     Since `E_R2 = phi * (mass_kg * net_heat_j_per_kg + full_charge_energy_j)`:
    #       `0.90 * (0.024 * net_heat + 40270.39) = 51844.5`
    #       -> `net_heat_j_per_kg = (51844.5 / 0.90 - 40270.39) / 0.024 = 722274.0 J/kg`
    #       -> `gas_chemical_fraction = 40989.6 / 51844.5 = 0.790626`.
    wall_m = float(meta["Cell-Casing-Thickness-µm"]) * 1e-6
    r_in = 0.009 - wall_m
    h_in = 0.065 - 2.0 * wall_m
    v_contents = math.pi * r_in * r_in * h_in
    hg2_elec = json.loads((ROOT / "examples/battery-models/lg-inr18650hg2-25c-charge-validated-v2.json").read_text())["parameters"]
    # Interpolate 50% SOC OCV
    soc, ocv = hg2_elec["soc"], hg2_elec["ocv_v"]
    ocv_mid = next(
        float(ocv[i]) + (0.5 - float(soc[i])) / (float(soc[i + 1]) - float(soc[i])) * (float(ocv[i + 1]) - float(ocv[i]))
        for i in range(len(soc) - 1)
        if float(soc[i]) <= 0.5 <= float(soc[i + 1])
    )
    e_full_j = 3.0 * 3600.0 * ocv_mid

    m_reac_kg = 0.024
    m_liq_kg = 0.0042
    phi = 0.90
    q_vap_chem = m_liq_kg * 3500000.0
    q_vap_lat = m_liq_kg * 500000.0

    target_total_j = fit_stats["corrected_total_energy_kj_mean"] * 1000.0
    target_body_j = fit_stats["cell_body_energy_kj_mean"] * 1000.0
    target_ejecta_j = fit_stats["ejecta_total_energy_kj_mean"] * 1000.0
    target_unrec_kg = fit_stats["unrecovered_gas_vapor_mass_g_mean"] * 1e-3

    e_r2_gas_fuel_j = target_ejecta_j - q_vap_chem
    e_r2_solid_gross_j = target_body_j + q_vap_lat
    e_r2_total_j = e_r2_gas_fuel_j + e_r2_solid_gross_j
    net_heat_j_per_kg = (e_r2_total_j / phi - e_full_j) / m_reac_kg
    gas_chem_frac = e_r2_gas_fuel_j / e_r2_total_j
    gas_yield = (target_unrec_kg - m_liq_kg) / (phi * m_reac_kg)

    # Evaluate against held-out Run104
    model_total_kj = (target_body_j + target_ejecta_j) / 1000.0
    check_run = check_runs[0]
    heldout_comparison = {
        "test_id": check_run["Test-ID"],
        "measured_total_energy_kj": check_run["Corrected-Total-Energy-Yield-kJ"],
        "model_total_energy_kj": model_total_kj,
        "total_energy_error_kj": model_total_kj - float(check_run["Corrected-Total-Energy-Yield-kJ"]),
        "total_energy_rel_error_pct": 100.0 * (model_total_kj - float(check_run["Corrected-Total-Energy-Yield-kJ"])) / float(check_run["Corrected-Total-Energy-Yield-kJ"]),
        "measured_body_energy_kj": check_run["Energy-Fraction-Cell-Body-kJ"],
        "model_body_energy_kj": target_body_j / 1000.0,
        "measured_ejecta_energy_kj": float(check_run["Energy-Fraction-Positive-Ejecta-kJ"]) + float(check_run["Energy-Fraction-Negative-Ejecta-kJ"]),
        "model_ejecta_energy_kj": target_ejecta_j / 1000.0,
        "measured_unrecovered_gas_g": check_run["Post-Test-Mass-Unrecovered-g"],
        "model_vented_gas_vapor_g": target_unrec_kg * 1e3,
    }

    component_payload = {
        "format_version": 1,
        "model_id": "lg-inr18650hg2",
        "component": "lg-inr18650hg2-ftrc-runaway-v1",
        "qualification": "candidate",
        "native_installed": True,
        "source": {
            "dataset": "nrel-battery-failure-databank-v2",
            "file": XLSX_REL,
            "sha256": xlsx_sha,
            "publication_doi": "10.1016/j.jpowsour.2024.234106",
            "fit_runs": [r["Test-ID"] for r in fit_runs],
            "heldout_check_runs": [r["Test-ID"] for r in check_runs],
        },
        "cell_characteristics": meta,
        "parameters": {
            "shell_thickness_m": wall_m,
            "bottom_vent_designed": False,
            "pre_test_cell_mass_kg": all_stats["pre_test_mass_g_mean"] * 1e-3,
            "contents_dimensions_m": [r_in, h_in],
            "contents_volume_m3": v_contents,
            "mass_kg": m_reac_kg,
            "volatile_initial_mass_kg": m_liq_kg,
            "precursor_yield": phi,
            "net_heat_j_per_kg": net_heat_j_per_kg,
            "full_charge_energy_j": e_full_j,
            "gas_chemical_fraction": gas_chem_frac,
            "gas_yield": gas_yield,
            "bottom_breach_observed_in_2_of_4_runs": True,
        },
        "scope_and_limits": (
            "Directly calibrates LG INR18650HG2 150 um steel can thickness, absence of engineered bottom vent, "
            "100% SOC total runaway enthalpy (~64.4 kJ fit mean vs 63.3 kJ held-out Run104), in-casing vs vented "
            "enthalpy partition (13.6% casing / 86.4% ejecta+gas), and unrecovered gas/vapor mass (~9.75 g vs 10.69 g held-out). "
            "Does NOT claim independent HWS-ARC Arrhenius onset calibration because S-FTRC triggers runaway with ~950 W external heaters."
        ),
        "fit_summary": fit_stats,
        "heldout_check": heldout_comparison,
    }

    audit_payload = {
        "campaign": "hg2-nrel-ftrc-20261121-r1",
        "source_sha256": xlsx_sha,
        "fit_summary": fit_stats,
        "check_summary": check_stats,
        "all_4_runs_summary": all_stats,
        "heldout_comparison": heldout_comparison,
        "raw_hg2_records": runs,
    }

    write_atomic(COMPONENT_OUT, component_payload)
    write_atomic(AUDIT_OUT, audit_payload)
    print(json.dumps({"component": str(COMPONENT_OUT), "heldout": heldout_comparison}, indent=2))


if __name__ == "__main__":
    main()
