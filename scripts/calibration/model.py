"""Search coordinates and strict compatibility of saved physical scenarios."""
import copy
import hashlib
import json
import math
import numpy as np

# Broad diagnostic bounds, NOT measured material confidence intervals.
# The radius parameter represents area pi*r^2 without modifying the mesh.
SPACE = (
    ("pressure_pa", 2e4, 1e6, "log"),
    ("radius_m", .0004, .002, "log"),
    ("r1_scale", .25, 100., "log"),
    ("r2_rate_at180_per_s", 1e-6, 1., "log"),
    ("r3_rate_scale", .1, 10., "log"),
    ("r3_activation_j_per_mol", 4e4, 12e4, "linear"),
    ("gas_chemical_fraction", .2, .8, "linear"),
    ("vapor_fuel_heat_j_kg", 2e6, 8e6, "log"),
    ("r1_access_time_s", 0., 600., "log1p"),
    ("precursor_yield", .2, 1., "linear"),
    ("r2_activation_j_per_mol", 8e4, 24e4, "linear"),
    ("gas_side_contact_scale", .25, 8., "log"),
    ("hot_contents_contact_scale", .5, 4., "log"),
    ("evaporation_rate_scale", .25, 8., "log"),
    ("gas_cap_contact_scale", .25, 8., "log"),
)
R2_PIVOT_K = 453.15
GAS_CONSTANT = 8.31446261815324


def region_bounds(region=None):
    """Explicit physical focus bounds; never silently widen a requested region."""
    region = region or {}
    unknown = set(region)-{v[0] for v in SPACE}
    if unknown:
        raise ValueError(f"Unknown search coordinates: {sorted(unknown)}")
    low={n:region.get(n,(lo,hi))[0] for n,lo,hi,_ in SPACE}
    high={n:region.get(n,(lo,hi))[1] for n,lo,hi,_ in SPACE}
    lower,upper=encode(low),encode(high)
    if np.any(lower>=upper):
        raise ValueError("Search region must have positive width in every coordinate")
    return lower,upper


def in_region(point, bounds):
    point=np.asarray(point)
    return bool(np.all(point>=bounds[0]-1e-12) and np.all(point<=bounds[1]+1e-12))
R3_FIELDS = ("reaction_rate_per_s", "reaction_reference_k",
             "reaction_activation_j_per_mol", "oxidizer_heat_j_per_kg",
             "ignition_temperature_k")


def encode(parameters):
    result = []
    for name, lo, hi, mode in SPACE:
        value = parameters[name]
        if not lo <= value <= hi:
            raise ValueError(f"{name}={value} outside [{lo}, {hi}]")
        if mode == "log":
            result.append(math.log(value/lo)/math.log(hi/lo))
        elif mode == "log1p":
            result.append(math.log1p(value-lo)/math.log1p(hi-lo))
        else:
            result.append((value-lo)/(hi-lo))
    return np.array(result)


def decode(point):
    point = np.asarray(point, dtype=float)
    if point.shape != (len(SPACE),) or not np.all(np.isfinite(point)) or np.any((point<0)|(point>1)):
        raise ValueError("Proposal is not inside the search box")
    return {name: float(lo*(hi/lo)**u if mode=="log" else
                       lo+math.expm1(u*math.log1p(hi-lo)) if mode=="log1p" else lo+(hi-lo)*u)
            for u,(name,lo,hi,mode) in zip(point,SPACE)}


def controls(scene, base):
    conversions = [m["contents"]["conversion"] for m in scene["battery_models"]]
    original = base["battery_models"][0]["contents"]["conversion"]
    gas = scene["assembly"]["gas_network"]
    valve_channels = [c for c in gas["channels"] if c.get("port_id","").endswith(":case:+z:outer")]
    if not valve_channels:
        raise ValueError("No existing safety valve")
    valve = valve_channels[0]["damage_opening"]["valve"]
    return dict(
        pressure_pa=valve["pressure_factor"]*valve_channels[0]["opening_pressure_pa"],
        radius_m=valve["radius_m"],
        r1_scale=conversions[0]["degradation_rate_per_s"]/original["degradation_rate_per_s"],
        r2_rate_at180_per_s=conversions[0]["reaction_rate_per_s"]*math.exp(
            conversions[0]["reaction_activation_j_per_mol"]/GAS_CONSTANT*
            (1/conversions[0]["reaction_reference_k"]-1/R2_PIVOT_K)),
        r2_activation_j_per_mol=conversions[0]["reaction_activation_j_per_mol"],
        r3_rate_scale=gas["combustion"]["reaction_rate_per_s"]/
                      base["assembly"]["gas_network"]["combustion"]["reaction_rate_per_s"],
        r3_activation_j_per_mol=gas["combustion"]["reaction_activation_j_per_mol"],
        gas_chemical_fraction=conversions[0]["gas_chemical_fraction"],
        vapor_fuel_heat_j_kg=gas["vapor_fuel_heat_j_kg"],
        r1_access_time_s=conversions[0].get("degradation_access_time_s",0.),
        precursor_yield=conversions[0].get("precursor_yield",1.),
        gas_side_contact_scale=side_contact_scale(scene, base),
        gas_cap_contact_scale=contact_scale(scene, base, cap_contacts),
        hot_contents_contact_scale=scene["battery_models"][0]["shell"]["contents_connectivity_per_m2"]["destroyed_background_conductance_w_per_k"] /
            base["battery_models"][0]["shell"]["contents_connectivity_per_m2"]["destroyed_background_conductance_w_per_k"],
        evaporation_rate_scale=conversions[0]["volatile_phase"]["relaxation_per_s"] /
            original["volatile_phase"]["relaxation_per_s"])


def side_contacts(scene):
    """Existing battery sidewall films only; never lids or enclosure contacts."""
    for contact in scene["assembly"]["gas_network"].get("thermal_contacts", []):
        if any(contact.get("port_id", "").endswith(f":case:{face}:outer")
               for face in ("+x", "-x", "+y", "-y")):
            yield contact


def side_contact_scale(scene, base):
    return contact_scale(scene, base, side_contacts)


def cap_contacts(scene):
    """Both battery lids only; one common coefficient, never a B17-specific fit."""
    for contact in scene["assembly"]["gas_network"].get("thermal_contacts", []):
        if any(contact.get("port_id", "").endswith(f":case:{face}:outer")
               for face in ("+z", "-z")):
            yield contact


def contact_scale(scene, base, select):
    actual, original = list(select(scene)), list(select(base))
    if len(actual) != len(original):
        raise ValueError("Sidewall thermal contact topology changed")
    for a, b in zip(actual, original):
        for key, value in b["connectivity"].items():
            if key.endswith("conductance_w_per_k") and value > 0:
                return a["connectivity"][key] / value
    return 1.


def candidate(base, parameters):
    encode(parameters)  # validate before writing a file
    scene = copy.deepcopy(base)
    for model in scene["battery_models"]:
        # Retain the intact contact and its damage kinetics; only the existing
        # destroyed-state conductance changes, equally for every battery.
        model["shell"]["contents_connectivity_per_m2"]["destroyed_background_conductance_w_per_k"] *= parameters["hot_contents_contact_scale"]
        law = model["contents"]["conversion"]
        law["volatile_phase"]["relaxation_per_s"] *= parameters["evaporation_rate_scale"]
        law["degradation_rate_per_s"] *= parameters["r1_scale"]
        law["reaction_activation_j_per_mol"] = parameters["r2_activation_j_per_mol"]
        # Pivot near onset: varying activation changes steepness without also
        # changing the declared rate at 180 C by many orders of magnitude.
        law["reaction_rate_per_s"] = parameters["r2_rate_at180_per_s"]*math.exp(
            -parameters["r2_activation_j_per_mol"]/GAS_CONSTANT*
            (1/law["reaction_reference_k"]-1/R2_PIVOT_K))
        law["degradation_access_time_s"] = parameters["r1_access_time_s"]
        law["precursor_yield"] = parameters["precursor_yield"]
        law["gas_chemical_fraction"] = parameters["gas_chemical_fraction"]
        law["volatile_phase"]["chemical_j_per_kg"] = parameters["vapor_fuel_heat_j_kg"]
    gas = scene["assembly"]["gas_network"]
    gas["combustion"]["reaction_rate_per_s"] *= parameters["r3_rate_scale"]
    # One fixture coefficient for every battery, preserving areas, topology,
    # temperature response and the existing connectivity law.
    for contact in side_contacts(scene):
        for key in contact["connectivity"]:
            if key.endswith("conductance_w_per_k"):
                contact["connectivity"][key] *= parameters["gas_side_contact_scale"]
    for contact in cap_contacts(scene):
        for key in contact["connectivity"]:
            if key.endswith("conductance_w_per_k"):
                contact["connectivity"][key] *= parameters["gas_cap_contact_scale"]
    gas["combustion"]["reaction_activation_j_per_mol"] = parameters["r3_activation_j_per_mol"]
    gas["vapor_fuel_heat_j_kg"] = parameters["vapor_fuel_heat_j_kg"]
    for compartment in gas["compartments"]:
        # Global law is authoritative; keep redundant serialized fields consistent.
        compartment.update(gas["combustion"])
    for channel in gas["channels"]:
        if channel.get("port_id","").endswith(":case:+z:outer"):
            valve = channel["damage_opening"]["valve"]
            valve["radius_m"] = parameters["radius_m"]
            valve["pressure_factor"] = parameters["pressure_pa"]/channel["opening_pressure_pa"]
    scene.setdefault("metadata",{})["bayesian_calibration"] = dict(
        parameters=parameters, calibrated=False, validation_passed=False,
        fixed="heater, geometry, initial capacities, mass, numerics, oxygen law, initial solid chemical potential",
        energy="precursor yield changes accessible stock versus inert/sterilized reserve; no new solid mass or energy; gas chemical fraction partitions R2 release; vapor energy is explicit initial stock")
    return scene


def canonical(scene):
    """Ignore provenance and inactive compartment copies, never geometry/heat/numerics."""
    value = copy.deepcopy(scene)
    value.pop("name",None);value.pop("metadata",None)
    value["numerics"]["simulation"].pop("duration_s",None)
    for model in value["battery_models"]:
        law=model["contents"]["conversion"]
        law.setdefault("degradation_access_time_s",0.)
        law.setdefault("precursor_yield",1.)
    gas = value["assembly"]["gas_network"]
    if "combustion" in gas:
        for compartment in gas["compartments"]:
            for key in R3_FIELDS:
                compartment.pop(key,None)
    return value


def compatible(scene, base, parameters):
    # Compare all actual parameters, not just a coarse source/model name.
    actual=canonical(scene); expected=canonical(candidate(base, parameters))
    for a,e in zip(actual["battery_models"],expected["battery_models"]):
        ac=a["shell"]["contents_connectivity_per_m2"]
        ec=e["shell"]["contents_connectivity_per_m2"]
        key="destroyed_background_conductance_w_per_k"
        if math.isclose(ac[key],ec[key],rel_tol=1e-12,abs_tol=0.): ec[key]=ac[key]
        a=a["contents"]["conversion"];e=e["contents"]["conversion"]
        if math.isclose(a["volatile_phase"]["relaxation_per_s"],e["volatile_phase"]["relaxation_per_s"],rel_tol=1e-12,abs_tol=0.):
            e["volatile_phase"]["relaxation_per_s"]=a["volatile_phase"]["relaxation_per_s"]
        # Only the exp/log pivot round-trip gets a relative rounding tolerance;
        # geometry, heater, inventories and every other field remain exact.
        if math.isclose(a["reaction_rate_per_s"],e["reaction_rate_per_s"],rel_tol=1e-12,abs_tol=0.):
            e["reaction_rate_per_s"]=a["reaction_rate_per_s"]
    for a, e in zip(list(side_contacts(actual)) + list(cap_contacts(actual)),
                    list(side_contacts(expected)) + list(cap_contacts(expected))):
        for key, value in e["connectivity"].items():
            if key.endswith("conductance_w_per_k") and key in a["connectivity"]:
                if math.isclose(a["connectivity"][key], value, rel_tol=1e-12, abs_tol=0.):
                    e["connectivity"][key] = a["connectivity"][key]
    return actual == expected


def fingerprint(scene):
    return hashlib.sha256(json.dumps(canonical(scene),sort_keys=True,separators=(",",":")).encode()).hexdigest()
