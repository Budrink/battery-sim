"""Read-only import of evidence; reject incompatible cores, fixtures and heaters."""
import json
from pathlib import Path
import numpy as np
from calibrate_r1_gate import sha
from .model import controls, encode, compatible
from .objective import observe, evaluation


def load_rows(path):
    rows=[]
    with Path(path).open() as stream:
        for line in stream:
            try: row=json.loads(line)
            except json.JSONDecodeError: continue
            if "batteries" in row: rows.append(row)
    return rows


def replay_seeds(paths, base):
    """Carry parameters across core changes, never old scores or physical state."""
    seeds=[]
    for path in paths:
        path=Path(path).resolve()
        scene=json.loads(path.read_text())
        parameters=controls(scene,base)
        point=encode(parameters)
        if not compatible(scene,base,parameters):
            raise ValueError(f"Replay seed changes fixed physics/heater/numerics: {path}")
        if any(np.linalg.norm(point-np.asarray(s["x"]))<1e-8 for s in seeds):
            continue
        seeds.append(dict(source=str(path),contract_sha256=sha(path),
                          parameters=parameters,x=point.tolist()))
    return seeds


def import_history(roots, base, core_sha, experiment_sha, experiment, target):
    observations=[]; audit=[]
    for root in roots:
        root=Path(root)
        try: status=json.loads((root/"status.json").read_text())
        except (OSError,ValueError):
            audit.append(dict(path=str(root),accepted=False,reason="missing status"));continue
        if status.get("status")=="running":
            raise ValueError(f"Stop old search before importing mutable results: {root}")
        lineage_ok=status.get("core_sha256")==core_sha and status.get("experiment_sha256")==experiment_sha
        for folder in sorted(root.glob("trial-*")):
            entry=dict(path=str(folder.resolve()),accepted=False)
            audit.append(entry)
            if not lineage_ok:
                entry["reason"]="different core or experiment";continue
            try:
                scene=json.loads((folder/"contract.json").read_text())
                result=json.loads((folder/"result.json").read_text())
                p=controls(scene,base); x=encode(p)
                if not compatible(scene,base,p):
                    entry["reason"]="different fixed physics, heater or numerics";continue
                if result["status"]=="failed":
                    entry["reason"]="solver failure is not a physical observation";continue
                rows=load_rows(folder/"trajectory.jsonl")
                m=observe(rows,experiment)
                ev=evaluation(m,target,completed=result["status"]=="completed",
                              reason=result.get("reason"))
                entry.update(parameters=p,metrics=m,evaluation=ev,
                             trajectory_sha256=sha(folder/"trajectory.jsonl"))
                if not ev["trainable"]:
                    entry["reason"]="censored prefix without demonstrated constraint violation";continue
                obs=dict(x=x.tolist(),**ev,wall_s=result.get("wall_s",0.),
                         source=str(folder.resolve()),parameters=p)
                duplicate=next((i for i,o in enumerate(observations)
                                if np.linalg.norm(x-np.array(o["x"]))<1e-8),None)
                if duplicate is None: observations.append(obs)
                elif obs["known_until_s"]>observations[duplicate]["known_until_s"]:
                    observations[duplicate]=obs
                entry.update(accepted=True,reason="compatible observed failure or complete result")
            except (KeyError,ValueError,OSError) as error:
                entry["reason"]=str(error)
    return observations,audit
