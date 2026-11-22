"""Retain checked protocol candidates without changing earlier model defaults."""
import argparse
import json
from pathlib import Path
from .sources import digest, save
from model_evidence import record


def retain(folder):
    folder=Path(folder)
    profile=json.loads((folder/'frozen-candidate.json').read_text())
    report=json.loads((folder/'report.json').read_text())
    numerics=json.loads((folder/'numerics.json').read_text())
    if not report['numerical_checks_passed'] or not all(r['passed'] for r in numerics.values()):
        raise ValueError('No numerically qualified export')
    model=profile['model_id']
    destination=Path('examples/battery-models')/(model+'-protocol-stock-research-v1.json')
    if destination.exists():
        raise FileExistsError(destination)
    profile['source_run']=str(folder)
    profile['source_hashes']={str(p):digest(p) for p in (folder/'plan.json',folder/'report.json',folder/'numerics.json')}
    profile['assessment']=report['aggregate']
    profile['promotion']='Research candidate only; not a validated material law or installed default'
    save(destination,profile)
    evidence=dict(source_run=str(folder),report=str(folder/'report.json'),report_sha256=digest(folder/'report.json'),
                  numerical_checks=dict(accepted=True,path=str(folder/'numerics.json'),sha256=digest(folder/'numerics.json')),
                  independent_validation=dict(accepted=False),assessment=report['aggregate'],
                  limits=profile['limitations'],native_installed=False)
    ident=record('constitutive_law',model+'-protocol-stock-research-v1',
                 dict(profile=str(destination),profile_sha256=digest(destination)),evidence,
                 compatibility=dict(model_id=model,stage='conditional-capacity-protocol-screen',
                                    algorithm='thermal-maturation-finite-stock',native_installed=False),
                 qualification='candidate',producer_core=digest(Path(__file__).with_name('thermal_maturation_kernel.cpp')),
                 activate_development=True)
    return dict(model=model,profile=str(destination),sha256=digest(destination),record=ident)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('folders',nargs='+',type=Path)
    args=ap.parse_args()
    for folder in args.folders:
        print(json.dumps(retain(folder)),flush=True)
