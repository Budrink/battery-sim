"""Joint calibration policy tests; these do not certify physical accuracy."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from calibration.model import candidate, controls, encode, decode, compatible, SPACE, region_bounds, in_region
from calibration.objective import evaluation, rejection, observe, rise_duration, confirmed_peak
from calibration.proposal import propose_joint
from calibration.refinement import select_anchor
from calibration.history import import_history, replay_seeds


def scene():
    return dict(name="fixture",metadata={"note":"kept out of physics"},
        numerics={"simulation":{"duration_s":3000,"minimum_dt_s":.005,"max_dt_s":.2}},
        battery_models=[{"shell":{"contents_connectivity_per_m2":{
            "active_conductance_w_per_k":990., "background_conductance_w_per_k":5.,
            "destroyed_background_conductance_w_per_k":950., "damage_rate_at_onset_per_s":1e-7}},
            "contents":{"heat_capacity":30,"conversion":{
            "degradation_rate_per_s":1e-6,"reaction_rate_per_s":1e-6,"reaction_reference_k":343.15,
            "reaction_activation_j_per_mol":100000,"net_heat_j_per_kg":2300000,
            "gas_chemical_fraction":.56,"volatile_phase":{"chemical_j_per_kg":3500000,"relaxation_per_s":10.}}}}],
        conditions={"heating_protocols":[{"proportional_w_per_k":.208,"feedforward_w":0}]},
        assembly={"gas_network":{"combustion":{"reaction_rate_per_s":1.4,
            "reaction_reference_k":600,"reaction_activation_j_per_mol":80000,
            "oxidizer_heat_j_per_kg":18000000,"ignition_temperature_k":0},
            "vapor_fuel_heat_j_kg":3500000,
            "compartments":[{"id":"gas","volume_m3":.001,"reaction_rate_per_s":1.8}],
            "channels":[{"port_id":"B10:case:+z:outer","opening_pressure_pa":3000000,
                "damage_opening":{"valve":{"radius_m":.001,"pressure_factor":400000/3000000,
                                          "center_m":[0,0]}}}]}})


class JointCalibrationTests(unittest.TestCase):
    def test_hot_contact_and_evaporation_do_not_change_cold_law_or_stock(self):
        base = scene(); p = controls(base, base)
        p.update(hot_contents_contact_scale=2., evaporation_rate_scale=4.)
        result = candidate(base, p)
        law = result['battery_models'][0]['shell']['contents_connectivity_per_m2']
        previous = base['battery_models'][0]['shell']['contents_connectivity_per_m2']
        self.assertEqual(law['destroyed_background_conductance_w_per_k'], 1900.)
        for key in ('active_conductance_w_per_k', 'background_conductance_w_per_k', 'damage_rate_at_onset_per_s'):
            self.assertEqual(law[key], previous[key])
        phase = result['battery_models'][0]['contents']['conversion']['volatile_phase']
        self.assertEqual(phase['relaxation_per_s'], 40.)
        self.assertEqual(phase['chemical_j_per_kg'], 3500000.)
        recovered = controls(result, base)
        self.assertEqual(recovered['hot_contents_contact_scale'], 2.)
        self.assertEqual(recovered['evaporation_rate_scale'], 4.)
        self.assertTrue(compatible(result, base, recovered))

    def test_peak_is_not_invented_from_unfinished_rising_prefix(self):
        self.assertIsNone(confirmed_peak([], []))
        self.assertIsNone(confirmed_peak([0,10,20], [100,500,700]))
        self.assertIsNone(confirmed_peak([0,10,20], [100,700,600]))
        self.assertEqual(confirmed_peak([0,10,20,30], [100,700,600,550]), 10.)

    def test_peak_score_penalizes_delayed_maximum_not_height(self):
        target = {'primary_s':1764.,'secondary_s':2140.}
        m = self.metrics(last_s=3000.,first_400_s=1770.,secondary_proxy_400_s=2150.,
            primary_rise_200_600_s=10.,experiment_rise_200_600_s=10.,
            primary_peak_s=1780.,experiment_primary_peak_s=1779.)
        good=evaluation(m,target,completed=True)['objective']
        m['primary_peak_s']=1850.
        late=evaluation(m,target,completed=True)['objective']
        self.assertAlmostEqual(late-good, 7.)
        m['primary_peak_s']=1900.
        failed=evaluation(m,target,completed=True)
        self.assertIsNone(failed['objective'])
        self.assertIn('primary_peak_more_than_100s_off',failed['violations'])

    def contact_scene(self):
        base = scene()
        base['assembly']['gas_network']['thermal_contacts'] = [
            dict(port_id=port, compartment='gas', thermal_volume=0,
                 connectivity=dict(active_conductance_w_per_k=.7,
                     background_conductance_w_per_k=.001,
                     destroyed_active_conductance_w_per_k=0.,
                     geometry_reference_logit=-4.),
                 gas_surface_connectivity={'reference_temperature_k':298.15})
            for port in ('B10:case:+x:outer', 'B17:case:-y:outer',
                         'B10:case:+z:outer', 'gasmesh:ABS:-x:outside:0')]
        return base

    def test_common_side_contact_scale_preserves_caps_geometry_and_source(self):
        base = self.contact_scene(); original = copy.deepcopy(base)
        p = controls(base, base); p['gas_side_contact_scale'] = 2.37
        result = candidate(base, p)
        self.assertEqual(base, original)
        contacts = result['assembly']['gas_network']['thermal_contacts']
        previous = base['assembly']['gas_network']['thermal_contacts']
        for i in (0, 1):
            self.assertAlmostEqual(contacts[i]['connectivity']['active_conductance_w_per_k'], .7*2.37)
            self.assertEqual(contacts[i]['connectivity']['geometry_reference_logit'], -4.)
            self.assertEqual(contacts[i]['gas_surface_connectivity'], previous[i]['gas_surface_connectivity'])
        self.assertEqual(contacts[2:], previous[2:])
        self.assertAlmostEqual(controls(result, base)['gas_side_contact_scale'], 2.37)
        self.assertTrue(compatible(result, base, controls(result, base)))
        self.assertTrue(compatible(base, base, controls(base, base)))

    def test_contact_history_rejects_individual_tuning_or_changed_geometry(self):
        base = self.contact_scene(); p = controls(base, base)
        p['gas_cap_contact_scale'] = 3.
        result = candidate(base, p)
        contacts = result['assembly']['gas_network']['thermal_contacts']
        previous = base['assembly']['gas_network']['thermal_contacts']
        self.assertAlmostEqual(contacts[2]['connectivity']['active_conductance_w_per_k'], 2.1)
        for index in (0, 1, 3):
            self.assertEqual(contacts[index], previous[index])
        self.assertEqual(result['battery_models'], candidate(base, controls(base, base))['battery_models'])
        self.assertAlmostEqual(controls(result, base)['gas_cap_contact_scale'], 3.)
        self.assertTrue(compatible(result, base, controls(result, base)))
        contacts[2]['thermal_volume'] = 1
        self.assertFalse(compatible(result, base, controls(result, base)))

    def test_side_contact_history_rejects_individual_tuning_or_changed_geometry(self):
        base = self.contact_scene(); p = controls(base, base)
        p['gas_side_contact_scale'] = 3.1
        result = candidate(base, p)
        result['assembly']['gas_network']['thermal_contacts'][1]['connectivity']['active_conductance_w_per_k'] *= 1.001
        self.assertFalse(compatible(result, base, controls(result, base)))
        result = candidate(base, p)
        result['assembly']['gas_network']['thermal_contacts'][0]['thermal_volume'] = 1
        self.assertFalse(compatible(result, base, controls(result, base)))

    def test_activation_change_preserves_rate_at_pivot(self):
        base=scene();p=controls(base,base);p.update(r2_rate_at180_per_s=.001236,
            r1_access_time_s=300.,r2_activation_j_per_mol=160000.)
        a=candidate(base,p)
        p['r2_activation_j_per_mol']=200000.;b=candidate(base,p)
        for value in (a,b):
            self.assertAlmostEqual(controls(value,base)['r2_rate_at180_per_s'],.001236)
            self.assertTrue(compatible(value,base,controls(value,base)))
        self.assertLess(b['battery_models'][0]['contents']['conversion']['reaction_rate_per_s'],
                        a['battery_models'][0]['contents']['conversion']['reaction_rate_per_s'])
        self.assertEqual(a['conditions'],base['conditions'])
        self.assertEqual(a['assembly'],b['assembly'])

    def test_region_validation_and_old_contract_roundtrip(self):
        base=scene();p=controls(base,base)
        self.assertTrue(compatible(base,base,p))
        for region in ({'r2_scale':[.1,1]}, {'r1_access_time_s':[400,200]},
                       {'r2_activation_j_per_mol':[100000,300000]}):
            with self.assertRaises(ValueError):region_bounds(region)
        bounds=region_bounds({'r1_access_time_s':[150,500],
                              'r2_activation_j_per_mol':[120000,200000]})
        self.assertFalse(in_region(encode(p),bounds))
        p.update(r1_access_time_s=300.,r2_activation_j_per_mol=160000.)
        self.assertTrue(in_region(encode(p),bounds))

    def test_focus_excludes_old_anchor_and_bounds_local_proposal(self):
        lower=np.full(len(SPACE),.45);upper=np.full(len(SPACE),.55)
        old=self.prefix([.2]*len(SPACE),warmup=-1.,vent=-1.,primary=-1.,secondary=-1.,thermal=-1.)
        fresh=self.prefix([.5]*len(SPACE),warmup=-.5,vent=-.8,primary=2.)
        point,info=propose_joint([old,fresh],len(SPACE),[.5]*len(SPACE),
                                bounds=(lower,upper),pool_size=32)
        self.assertTrue(in_region(point,(lower,upper)))
        self.assertEqual(info['observations'],1)
        self.assertAlmostEqual(point[3],.55)
        with self.assertRaises(ValueError):
            propose_joint([old],len(SPACE),[.2]*len(SPACE),bounds=(lower,upper))

    def test_full_gp_stays_inside_focus(self):
        lower=np.full(len(SPACE),.45);upper=np.full(len(SPACE),.55)
        row=dict(x=[.5]*len(SPACE),complete=True,constraint=0.,objective=3.,
                 constraint_observations={'warmup':-.5,'vent':-.8,'primary':-.8,
                                          'secondary':-.8,'thermal':-1.})
        point,info=propose_joint([row],len(SPACE),[.5]*len(SPACE),
                                bounds=(lower,upper),pool_size=32)
        self.assertTrue(in_region(point,(lower,upper)))
        self.assertEqual(info['feasible_completed'],1)

    def test_front_duration_is_interpolated_not_invented(self):
        self.assertAlmostEqual(rise_duration([0,5,10],[100,400,700]),20/3)
        self.assertIsNone(rise_duration([0,5,10],[100,400,500]))
        self.assertIsNone(rise_duration([],[]))

    def test_cold_shoulder_does_not_invalidate_warmup(self):
        m=self.metrics(last_s=2065.,T5_proxy_c=460.,T5_exp_c=560.,
                       first_400_s=1775.,secondary_proxy_400_s=2060.)
        ev=evaluation(m,{"primary_s":1764.,"secondary_s":2140.},
                      reason="post1500_sustained_temperature_divergence")
        self.assertLess(ev["constraint_observations"]["warmup"],0)
        self.assertGreater(ev["constraint_observations"]["thermal"],0)
        self.assertEqual(ev["postburst_bias_k"],-100.)
        row=dict(x=[.5]*len(SPACE),**ev)
        point,info=propose_joint([row],len(SPACE),[.5]*len(SPACE),pool_size=32)
        self.assertEqual(info["refinement_stage"],"thermal")
        self.assertEqual(info["changed_parameter"],"gas_chemical_fraction")
        self.assertLess(point[6],.5)
        np.testing.assert_array_equal(point[[0,1,4,5,7]],np.full(5,.5))

    def test_missing_cascade_still_precedes_cold_shoulder(self):
        row=self.prefix([.5]*len(SPACE),warmup=-.5,vent=-.8,primary=-.4,thermal=3.)
        stage,_=select_anchor([row]);self.assertEqual(stage,"secondary")

    def test_replay_preserves_parameters_but_not_old_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);base=self.contact_scene();p=decode(np.full(len(SPACE),.6));saved=candidate(base,p)
            path=root/"contract.json";path.write_text(json.dumps(saved))
            (root/"result.json").write_text(json.dumps({"objective":-999,"complete":True}))
            seeds=replay_seeds([path,path],base)
            self.assertEqual(len(seeds),1)
            np.testing.assert_allclose(seeds[0]["x"],encode(p))
            self.assertNotIn("objective",seeds[0]);self.assertNotIn("complete",seeds[0])
            self.assertTrue(compatible(candidate(base,seeds[0]["parameters"]),base,p))
            saved["conditions"]["heating_protocols"][0]["feedforward_w"]=9.
            path.write_text(json.dumps(saved))
            with self.assertRaises(ValueError):replay_seeds([path],base)

    def test_empty_native_output_is_not_a_training_observation(self):
        self.assertEqual(observe([],None),{})
        self.assertFalse(evaluation({}, {})["trainable"])

    def test_roundtrip_bounds(self):
        for x in (np.zeros(len(SPACE)),np.ones(len(SPACE)),np.full(len(SPACE),.4)):
            np.testing.assert_allclose(encode(decode(x)),x,atol=1e-12)
        with self.assertRaises(ValueError):decode([-1]*len(SPACE))

    def test_only_requested_physics_changes(self):
        base=self.contact_scene(); before=copy.deepcopy(base)
        p=decode(np.full(len(SPACE),.6)); result=candidate(base,p)
        self.assertEqual(base,before)
        self.assertEqual(result["conditions"],base["conditions"])
        self.assertEqual(result["numerics"],base["numerics"])
        self.assertEqual(result["assembly"]["gas_network"]["compartments"][0]["volume_m3"],.001)
        r=result["battery_models"][0]["contents"]
        self.assertEqual(r["heat_capacity"],30)
        self.assertEqual(r["conversion"]["net_heat_j_per_kg"],2300000)
        self.assertEqual(r["conversion"]["reaction_activation_j_per_mol"],p["r2_activation_j_per_mol"])
        gas=result["assembly"]["gas_network"]
        self.assertEqual(gas["combustion"]["oxidizer_heat_j_per_kg"],18000000)
        self.assertEqual(gas["vapor_fuel_heat_j_kg"],r["conversion"]["volatile_phase"]["chemical_j_per_kg"])
        self.assertTrue(compatible(result,base,p))
        np.testing.assert_allclose(encode(controls(result,base)),encode(p))

    def test_compatibility_rejects_heater_geometry_core_independent(self):
        base=scene();p=controls(base,base);other=copy.deepcopy(base)
        other["conditions"]["heating_protocols"][0]["feedforward_w"]=5.
        self.assertFalse(compatible(other,base,p))
        other=copy.deepcopy(base)
        other["assembly"]["gas_network"]["compartments"][0]["volume_m3"]=.002
        self.assertFalse(compatible(other,base,p))
        other=copy.deepcopy(base);other["name"]="new";other["metadata"]={}
        self.assertTrue(compatible(other,base,p))

    def metrics(self,**changes):
        m=dict(last_s=1500.,T5_proxy_c=140.,T5_exp_c=140.,vent_onset_c=130.,
               first_400_s=None,secondary_proxy_400_s=None,warmup_rmse_k=3.,
               warmup_max_abs_k=9.,shoulder_rmse_k=None)
        m.update(changes);return m

    def test_unknown_future_not_success_or_failure(self):
        ev=evaluation(self.metrics(),{"primary_s":1764.,"secondary_s":2157.})
        self.assertFalse(ev["trainable"]);self.assertIsNone(ev["objective"])
        self.assertNotIn("primary",ev["constraint_observations"])
        self.assertLess(ev["constraint_observations"]["vent"],0)
        self.assertIsNone(ev["first_400_s"])

    def test_missed_primary_is_censored_not_fake_event(self):
        ev=evaluation(self.metrics(last_s=1865.,T5_proxy_c=160.),
                      {"primary_s":1764.,"secondary_s":2157.})
        self.assertTrue(ev["trainable"]);self.assertGreater(ev["constraint"],0)
        self.assertIsNone(ev["objective"]);self.assertIsNone(ev["first_400_s"])
        self.assertNotIn("secondary",ev["constraint_observations"])

    def test_cooling_cannot_compensate_missing_cascade(self):
        ev=evaluation(self.metrics(last_s=3000.,first_400_s=1764.,shoulder_rmse_k=0.),
                      {"primary_s":1764.,"secondary_s":2157.},completed=True)
        self.assertFalse(ev["burst_screen_passed"]);self.assertIsNone(ev["objective"])
        self.assertGreater(ev["constraint"],0)

    def test_full_candidate_can_train_objective(self):
        ev=evaluation(self.metrics(last_s=3000.,first_400_s=1769.,
                      secondary_proxy_400_s=2162.,shoulder_rmse_k=25.),
                      {"primary_s":1764.,"secondary_s":2157.},completed=True)
        self.assertTrue(ev["burst_screen_passed"]);self.assertEqual(ev["constraint"],0)
        self.assertGreater(ev["objective"],0)

    def test_secondary_pruned_after_deadline(self):
        m=self.metrics(last_s=2260.,first_400_s=1764.)
        self.assertEqual(rejection(m,{"primary_s":1764.,"secondary_s":2157.}),
                         "secondary_more_than_100s_late")

    def test_deterministic_joint_proposal_no_duplicate(self):
        observations=[dict(x=[.2]*len(SPACE),complete=False,constraint=1.,objective=None,
                           constraint_observations={"warmup":-.5,"vent":-.9,"primary":2.}),
                      dict(x=[.6]*len(SPACE),complete=False,constraint=2.,objective=None,
                           constraint_observations={"warmup":-.5,"vent":1.,"primary":1.})]
        a,info=propose_joint(observations,len(SPACE),[.5]*len(SPACE),pool_size=128)
        b,_=propose_joint(observations,len(SPACE),[.5]*len(SPACE),pool_size=128)
        np.testing.assert_array_equal(a,b)
        self.assertTrue(np.all((a>=0)&(a<=1)))
        self.assertIn("gp",info["method"])
        self.assertEqual(info["refinement_stage"],"primary")
        self.assertEqual(info["local_observations"],1)
        self.assertEqual(info["changed_parameter"],"r2_rate_at180_per_s")
        np.testing.assert_array_equal(a[[0,1,2,4,5,6,7]],np.full(7,.2))
        for r in observations:self.assertGreater(np.linalg.norm(a-np.array(r["x"])),1e-4)

    def prefix(self, x, **gates):
        return dict(x=list(x), complete=False, objective=None, constraint=2.,
                    constraint_observations=gates, source="test-prefix")

    def test_partial_primary_anchor_beats_small_missing_vent_penalty(self):
        missing=self.prefix([.1]*len(SPACE),warmup=-.5,vent=1.01)
        late=self.prefix([.5]*len(SPACE),warmup=-.5,vent=-.8,primary=2.2)
        stage,anchor=select_anchor([missing,late])
        self.assertEqual(stage,"primary");self.assertIs(anchor,late)

    def test_unknown_event_does_not_advance_stage(self):
        row=self.prefix([.5]*len(SPACE),warmup=-.5,vent=-.8)
        stage,_=select_anchor([row]);self.assertEqual(stage,"primary")

    def test_early_primary_slows_rates_and_late_primary_accelerates(self):
        row=self.prefix([.5]*len(SPACE),warmup=-.5,vent=-.8,primary=2.)
        late,_=propose_joint([row],len(SPACE),[.5]*len(SPACE),pool_size=32)
        row["timing_errors_s"]={"primary":-300.}
        early,_=propose_joint([row],len(SPACE),[.5]*len(SPACE),pool_size=32)
        self.assertGreater(late[3],.5);self.assertLess(early[3],.5)

    def test_next_probe_is_steepness_after_failed_onset_rate(self):
        row=self.prefix([.5]*len(SPACE),warmup=-.5,vent=-.8,primary=2.)
        point,_=propose_joint([row],len(SPACE),[.5]*len(SPACE),pool_size=32)
        failed=self.prefix(point,warmup=2.,vent=-.7,primary=3.)
        second,info=propose_joint([row,failed],len(SPACE),[.5]*len(SPACE),pool_size=32)
        self.assertEqual(info["changed_parameter"],"r2_activation_j_per_mol")
        np.testing.assert_array_equal(second[[0,1,2,4,5,6,7]],np.full(7,.5))
        self.assertGreater(second[10],.5)

    def test_local_gp_never_changes_frozen_combustion(self):
        rows=[self.prefix([.5]*len(SPACE),warmup=-.5,vent=-.8,primary=2.)]
        for axis in (0,2,3,8,9,10):
            x=np.full(len(SPACE),.5);x[axis]+=.06
            rows.append(self.prefix(x,warmup=-.4,vent=-.6,primary=2.1))
        point,info=propose_joint(rows,len(SPACE),[.5]*len(SPACE),pool_size=64)
        self.assertEqual(info["proposal_kind"],"local-expected-prefix-improvement")
        np.testing.assert_array_equal(point[[1,4,5,6,7]],np.full(5,.5))
        self.assertLessEqual(np.max(np.abs(point-.5)),.08+1e-12)

    def test_secondary_unlocks_combustion_without_rewriting_r1_r2(self):
        row=self.prefix([.5]*len(SPACE),warmup=-.5,vent=-.8,primary=-.7,secondary=1.)
        point,info=propose_joint([row],len(SPACE),[.5]*len(SPACE),pool_size=32)
        self.assertEqual(info["refinement_stage"],"secondary")
        self.assertIn("r3_rate_scale",info["active_parameters"])
        np.testing.assert_array_equal(point[[0,2,3]],np.full(3,.5))

    def test_vent_refinement_does_not_rewrite_chemistry(self):
        row=self.prefix([.5]*len(SPACE),warmup=-.5,vent=2.)
        row["vent_onset_c"]=70.
        point,info=propose_joint([row],len(SPACE),[.5]*len(SPACE),pool_size=32)
        self.assertEqual(info["refinement_stage"],"vent")
        self.assertGreater(point[0],.5)
        np.testing.assert_array_equal(point[2:],np.full(len(SPACE)-2,.5))

    def test_access_time_and_stock_share_are_independent_controls(self):
        base=scene();p=controls(base,base)
        self.assertEqual(p["r1_access_time_s"],0.)
        p.update(r1_access_time_s=30.,precursor_yield=.65)
        changed=candidate(base,p);c=changed["battery_models"][0]["contents"]["conversion"]
        self.assertEqual(c["degradation_access_time_s"],30.)
        self.assertEqual(c["precursor_yield"],.65)
        self.assertEqual(c["net_heat_j_per_kg"],base["battery_models"][0]["contents"]["conversion"]["net_heat_j_per_kg"])
        np.testing.assert_allclose(encode(controls(changed,base)),encode(p))
        self.assertTrue(compatible(changed,base,p))
        self.assertEqual(changed["conditions"],base["conditions"])

    def test_old_core_cannot_import_even_with_new_optional_defaults(self):
        base=scene();p=controls(base,base)
        self.assertTrue(compatible(base,base,p))
        p["r1_access_time_s"]=-1.
        with self.assertRaises(ValueError):candidate(base,p)

    def test_history_rejects_wrong_core(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/"trial-000").mkdir()
            (root/"status.json").write_text(json.dumps(dict(status="stopped",core_sha256="old",
                                                           experiment_sha256="experiment")))
            obs,audit=import_history([root],scene(),"new","experiment",None,{})
            self.assertFalse(obs);self.assertEqual(audit[0]["reason"],"different core or experiment")


if __name__=="__main__":unittest.main()
