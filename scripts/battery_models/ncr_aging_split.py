"""Explicit carry-forward and declared repair of training coverage.

Original repository split roles are retained (not publisher-defined roles). A prior fit plan can establish that a development
cell was already used to identify the inherited law; it cannot unseal final data.
"""
import json
import hashlib
from pathlib import Path


def extension_allows(cell, declared_role, path):
    extension=json.loads(path.read_text())
    if extension.get('kind')!='training_coverage_extension' or extension.get('final_opened') is not False:
        raise ValueError('Explicit training extension with sealed final set required')
    policy=Path(extension['base_policy'])
    if hashlib.sha256(policy.read_bytes()).hexdigest()!=extension['base_policy_sha256']:
        raise ValueError('Training extension base split changed')
    roles={r['physical_cell']:r['role'] for r in json.loads(policy.read_text())['files']}
    added=extension['added_fit_cells'];retained=extension['retained_development_cells']
    if (len(set(added))!=len(added) or not extension.get('reason') or not retained
            or set(added)&set(retained)
            or any(roles.get(c)!='development_check' for c in added+retained)):
        raise ValueError('Coverage extension must preserve separate development and final cells')
    if roles.get(cell)!=declared_role:raise ValueError('Caller role differs from base split')
    return cell in added


def training_allowed(cell, declared_role, legacy_fit_plan=None, fit_extension_plan=None):
    if declared_role == 'fit':
        return True
    if declared_role != 'development_check':
        return False
    if fit_extension_plan is not None and extension_allows(cell,declared_role,fit_extension_plan):
        return True
    if legacy_fit_plan is None:return False
    plan=json.loads(legacy_fit_plan.read_text())
    if plan.get('final_opened') is not False:
        raise ValueError('Legacy fit plan must explicitly keep final cells sealed')
    return cell in plan['fit']
