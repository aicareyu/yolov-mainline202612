"""Expected parts of each camera view: which are not found, and how the setting is kept."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "tests"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import app as station
import test_model_evaluation as model_tests
from training.models import expected

HTTP = "/training/expected-parts"


def place(x, y=.5, name="PRESENT"):
    return {"name": name, "box": [x, y, .02, .02]}


def seen(x, y=.5, name="PRESENT"):
    return {"class_name": name, "class": "Missing" if name == "ABSENT" else "Present", "bbox": [x, y, .02, .02]}


class MatchingTests(unittest.TestCase):
    def lost(self, places, detections, reach=.05, size=(1000, 1000)):
        return [item["box"][0] for item in expected.not_found({"places": places, "reach": reach}, detections, *size)]

    def test_every_place_needs_its_own_part(self):
        places = [place(.3), place(.33), place(.8)]
        self.assertEqual(self.lost(places, [seen(.8), seen(.31), seen(.34)]), [])
        self.assertEqual(self.lost(places, [seen(.8), seen(.33)]), [.3])  # One part between two places counts once.
        self.assertEqual(self.lost(places, [seen(.3), seen(.33), seen(.5)]), [.8])  # An extra part elsewhere does not help.
        self.assertEqual(self.lost(places, []), [.3, .33, .8])

    def test_as_many_places_as_possible_get_a_part(self):
        # The part at .34 is nearest to the second place, but then nothing is left for the first one.
        self.assertEqual(self.lost([place(.30), place(.34)], [seen(.34), seen(.38)]), [])

    def test_how_far_a_part_may_be(self):
        self.assertEqual(self.lost([place(.5)], [seen(.54)]), [])
        self.assertEqual(self.lost([place(.5)], [seen(.56)]), [.5])
        self.assertEqual(self.lost([place(.5)], [seen(.56)], .1), [])
        # The share of the longer side counts in both directions.
        self.assertEqual(self.lost([place(.5)], [seen(.5, .56)], size=(2000, 1000)), [])
        self.assertEqual(self.lost([place(.5)], [seen(.5, .56)], size=(1000, 2000)), [.5])

    def test_reported_missing_parts_count_once(self):
        self.assertEqual(self.lost([place(.5)], [seen(.5, name="ABSENT")]), [])
        self.assertEqual(self.lost([place(.5), place(.8)], [seen(.5, name="ABSENT")]), [.8])
        self.assertEqual(self.lost([place(.5, name="Absent")], [seen(.5)]), [])  # The part is fitted now.

    def test_the_kind_of_part_counts(self):
        self.assertEqual(self.lost([place(.5, name="Bolt")], [seen(.5, name="nut")]), [.5])
        self.assertEqual(self.lost([place(.5, name="Bolt")], [seen(.5, name="bolt ")]), [])


class SettingTests(model_tests.ModelCase):
    def setUp(self):
        super().setUp()
        images = self.ok(self.client.get(f"{self.base}/browse?state=reviewed"))["images"]
        self.image = images[0]["image_id"]

    def put(self, view="TOP", status=200, client=None, **body):
        answer = (client or self.client).post(f"{HTTP}/{view}", json={"confirm": True, "image_id": self.image, **body})
        return self.ok(answer, status)

    def test_set_change_and_remove(self):
        self.assertEqual(self.overview()["expected"], {})
        accepted = [item for item in self.ok(self.client.get(f"/annotation/images/{self.image}/annotations"))["annotations"] if item["status"] == "accepted"]
        photo = self.ok(self.client.get(f"{HTTP}/photo/{self.image}"))
        self.assertEqual(len(photo["places"]), len(accepted))
        found = self.put()["expected"]
        self.assertEqual((list(found), found["TOP"]["places"], found["TOP"]["reach"], found["TOP"]["set_by"]), (["TOP"], photo["places"], .05, "admin"))
        self.assertEqual(self.put(reach=.1)["expected"]["TOP"]["reach"], .1)
        self.put("LHS")
        self.assertEqual(self.overview()["expected"].keys(), {"TOP", "LHS"})
        # The setting stays as it was chosen when the annotations change later.
        self.ok(self.client.delete(f"/annotation/annotations/{accepted[0]['annotation_id']}"))
        self.assertEqual(self.overview()["expected"]["TOP"]["places"], photo["places"])
        self.assertEqual(list(self.send(f"{HTTP}/TOP/remove", {"confirm": True})["expected"]), ["LHS"])

    def test_what_is_refused(self):
        self.put("BACK", 400)
        for reach in (0, .5, "0.1", True, None):
            self.put(status=400, reach=reach)
        for image in (None, 5, ""):
            self.put(status=400, image_id=image)
        self.put(status=404, image_id="unknown")
        self.ok(self.client.post(f"{HTTP}/TOP", json={"image_id": self.image}), 400)  # Not confirmed
        first = self.ok(self.client.get(f"/annotation/images/{self.image}/annotations"))["annotations"][0]
        self.ok(self.client.post(f"/annotation/images/{self.image}/annotations", json={"class_name": first["class_name"], "bbox_cx": .5, "bbox_cy": .5, "bbox_width": .1, "bbox_height": .1}))
        self.assertIn("nobody has checked", self.put(status=409)["error"])
        guest = station.app.test_client()
        self.put(status=401, client=guest)
        guest.post("/auth/login", json={"username": "operator", "password": "operator123"})
        guest.post("/projects/open", json={"projectId": self.project["projectId"]})
        self.put(status=403, client=guest)
        self.assertEqual(self.overview()["expected"], {})


if __name__ == "__main__":
    unittest.main()
