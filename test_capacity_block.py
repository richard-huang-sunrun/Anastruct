import contextlib
import copy
import io
import json
import unittest

from current_calculation import app

ROOF = {
    "id": "Roof 01A", "index": 0, "rooftype": "Comp Shingle", "membertype": "Rafter", "memberspacing": 24,
    "roofheight": 25, "etor": 16.33, "pitch": 35, "ASCE": "7-16", "patio": False, "vaulted": False,
    "bending_stress_Fb": 875.0, "modulus_E": 1400000.0, "member_A": 12, "member_I": 36.0,
    "modulus_E_minimum": 510000.0, "shear_stress_Fv": 135.0, "specific_gravity_G": 0.42, "framing_breadth": 2,
    "framing_depth": 6, "snow_pre_pv": 35.0, "snow_post_pv": 35.0, "wind_pressure_down": 16.0,
    "wind_pressure_up": -16.0, "dead_load_roofing": 10.0, "dead_load_pv": 3, "live_load_pre_pv": 15.6,
    "live_load_post_pv": 0, "CF_B": 1.3, "CF_T": 1.3, "CF_C": 1.1, "Cr": 1.15, "CD_D": 0.9, "CD_L": 1.25,
    "CD_S": 1.15, "CD_W": 1.6, "overhang": 0.0, "mod_locations": [11.0, 14.75],
    "span_locations": [1.0, 14.58, 0.0, 0.0], "snow_includes_asce_factor": True,
}


def post(payload):
    with contextlib.redirect_stdout(io.StringIO()):
        resp = app.test_client().post("/", data=json.dumps(payload), content_type="application/json")
    return resp.status_code, resp.get_json()


class TestCapacityBlock(unittest.TestCase):
    def test_capacity_only_when_requested(self):
        status, plain = post({"roofs": [copy.deepcopy(ROOF)]})
        self.assertEqual(status, 200)
        self.assertNotIn("capacity", plain[0])

        status, detailed = post({"roofs": [copy.deepcopy(ROOF)], "include_capacity": True})
        self.assertEqual(status, 200)
        cap = detailed[0]["capacity"]
        self.assertEqual(cap["inputs"]["breadth"], 2.0)
        self.assertEqual(cap["inputs"]["spacing"], 24.0)
        out = cap["outputs"]
        self.assertAlmostEqual(out["S"], 12.0)
        self.assertAlmostEqual(out["Fv_prime_D"], 135 * 0.9)
        self.assertAlmostEqual(out["Fb_prime_pos_S"], 875 * 1.3 * 1.15 * 1.15)
        self.assertAlmostEqual(out["Fb_prime_neg_S"], out["Fb_prime_pos_S"] * out["CL_neg_S"])
        self.assertAlmostEqual(out["V_allowable_S"], 2 / 3 * 12 * 135 * 1.15)

    def test_capacity_flag_does_not_change_results(self):
        _, plain = post({"roofs": [copy.deepcopy(ROOF)]})
        _, detailed = post({"roofs": [copy.deepcopy(ROOF)], "include_capacity": True})
        detailed[0].pop("capacity")
        self.assertEqual(plain, detailed)


if __name__ == "__main__":
    unittest.main()
