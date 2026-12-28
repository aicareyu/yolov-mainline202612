"""The studio in a real browser: drawing, editing, undo, autosave, and SAM2 correction."""

import os
import shutil
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "tests"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from werkzeug.serving import make_server

import test_annotation_studio as studio_tests
from chrome import CHROME, CONTROL, SHIFT, Chrome

WIDTH, HEIGHT = studio_tests.WIDTH, studio_tests.HEIGHT


class ShapeMathTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
    def test_shared_drawing_code(self):
        done = subprocess.run(["node", "--test", str(ROOT / "tests" / "js" / "shapes.test.js")], capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stdout[-3000:] + done.stderr[-1000:])


@unittest.skipUnless(CHROME, "Chrome is not installed")
class BrowserTests(studio_tests.StudioCase):
    @classmethod
    def setUpClass(cls):
        cls.server = make_server("127.0.0.1", 0, studio_tests.app.app, threaded=True)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.address = f"http://127.0.0.1:{cls.server.server_port}"
        cls.chrome = Chrome()

    @classmethod
    def tearDownClass(cls):
        cls.chrome.close()
        cls.server.shutdown()

    def setUp(self):
        super().setUp()
        checkpoint = self.folder / "model.pt"
        checkpoint.write_bytes(b"test")
        studio_tests.engine.checkpoint_path = checkpoint
        studio_tests.engine.factory = lambda path: studio_tests.FakePredictor()
        self.chrome.errors.clear()
        self.addCleanup(lambda: self.assertEqual(self.chrome.errors, []))
        self.sign_in("admin", "admin123")

    def sign_in(self, name, password):
        self.chrome.open(self.address + "/platform#datasets")
        self.chrome.run(f"""(async () => {{
            const send = (url, body) => fetch(url, {{method:'POST', headers:{{'Content-Type':'application/json'}}, body:JSON.stringify(body)}});
            await send('/auth/login', {{username:'{name}', password:'{password}'}});
            await send('/projects/open', {{projectId:'{self.project['projectId']}'}});
        }})()""")
        self.look(self.image)

    def look(self, image):
        self.chrome.open("about:blank")
        self.chrome.open(f"{self.address}/platform#studio/{self.dataset['dataset_id']}/{image}")
        self.ready(1)

    def ready(self, index):
        self.chrome.wait(f"document.getElementById('studioname').textContent === 'frame-{index}.png' && !document.getElementById('studio').hidden"
                         " && !document.querySelector('#studioassist').hidden | !Platform.canEdit")
        time.sleep(0.15)  # The picture and the first drawing.
        self.stage = self.chrome.run("(() => { const r = document.getElementById('studiocanvas').getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; })()")

    def at(self, x, y):
        """Page position of a point given as fractions of the image, which is shown fitted."""
        left, top, width, height = self.stage
        scale = min(width / WIDTH, height / HEIGHT)
        return left + (width - WIDTH * scale) / 2 + x * WIDTH * scale, top + (height - HEIGHT * scale) / 2 + y * HEIGHT * scale

    def saved(self):
        self.chrome.wait("document.getElementById('studiosaved').textContent === 'Saved'")
        return self.client.get(f"/annotation/images/{self.image}/studio").get_json()["annotations"]

    def draw_box(self, start=(0.25, 0.25), end=(0.5, 0.75)):
        self.chrome.press("b")
        self.chrome.drag(self.at(*start), self.at(*end))
        return self.saved()[-1]

    def near(self, row, cx, cy, width, height):
        for key, value in zip(("bbox_cx", "bbox_cy", "bbox_width", "bbox_height"), (cx, cy, width, height)):
            self.assertAlmostEqual(row[key], value, delta=0.004, msg=key)

    def test_draw_move_resize_and_undo_a_box(self):
        row = self.draw_box()
        self.near(row, 0.375, 0.5, 0.25, 0.5)
        self.chrome.press("v")
        self.chrome.drag(self.at(0.375, 0.5), self.at(0.5, 0.5))
        self.near(self.saved()[0], 0.5, 0.5, 0.25, 0.5)
        self.chrome.drag(self.at(0.625, 0.75), self.at(0.75, 1.1))  # A corner, dragged past the edge.
        self.near(self.saved()[0], 0.5625, 0.625, 0.375, 0.75)
        self.chrome.press("z", CONTROL)
        self.chrome.press("z", CONTROL)
        self.near(self.saved()[0], 0.375, 0.5, 0.25, 0.5)
        self.chrome.press("z", CONTROL)
        self.assertEqual(self.saved(), [])
        self.chrome.press("z", CONTROL | SHIFT)
        again = self.saved()[0]
        self.assertEqual((again["annotation_id"], again["bbox_cx"]), (row["annotation_id"], row["bbox_cx"]))
        self.chrome.press("Delete")
        self.assertEqual(self.saved(), [])

    def test_a_click_does_not_move_an_annotation(self):
        row = self.draw_box()
        self.chrome.press("e")
        self.chrome.wait("document.getElementById('studiofacts').textContent.startsWith('Accepted')")
        self.chrome.press("v")
        x, y = self.at(0.375, 0.5)
        self.chrome.drag((x, y), (x + 1, y + 1))
        time.sleep(0.9)
        kept = self.saved()[0]
        self.assertEqual((kept["bbox_cx"], kept["status"]), (row["bbox_cx"], "accepted"))
        self.chrome.press("ArrowRight")
        self.assertEqual(self.saved()[0]["status"], "draft")

    def test_draw_and_reshape_a_polygon(self):
        self.chrome.press("p")
        for point in ((0.2, 0.2), (0.6, 0.2), (0.6, 0.8), (0.2, 0.8)):
            self.chrome.click(*self.at(*point))
        self.chrome.click(*self.at(0.2, 0.2))
        points = studio_tests.json.loads(self.saved()[0]["polygon_json"])
        self.assertEqual(len(points), 4)
        self.chrome.press("v")
        self.chrome.drag(self.at(0.4, 0.2), self.at(0.4, 0.05))  # Pulls a new point out of the top edge.
        points = studio_tests.json.loads(self.saved()[0]["polygon_json"])
        self.assertEqual(len(points), 5)
        self.assertAlmostEqual(points[1][1], 0.05, delta=0.01)
        self.chrome.press("Delete")  # The point that was just dragged.
        self.assertEqual(len(studio_tests.json.loads(self.saved()[0]["polygon_json"])), 4)
        self.chrome.click(*self.at(0.4, 0.5))
        self.chrome.press("Delete")
        self.assertEqual(self.saved(), [])

    def test_leaving_at_once_saves_first(self):
        self.chrome.press("b")
        self.chrome.drag(self.at(0.25, 0.25), self.at(0.5, 0.75))
        self.chrome.press("d")  # Next image, before the save delay has passed.
        self.ready(2)
        self.assertEqual(self.rows("SELECT COUNT(*) FROM annotations WHERE image_id = ?", self.images[1]), [(1,)])
        self.chrome.press("a")
        self.ready(1)
        self.assertEqual(self.chrome.run("document.querySelectorAll('#studiolist li').length"), 1)

    def test_a_failed_save_keeps_the_work_and_the_page(self):
        self.chrome.run("window.realFetch = window.fetch; window.fetch = (url, options) => String(url).endsWith('/changes') ? Promise.reject(new Error('down')) : realFetch(url, options); 1")
        self.chrome.press("b")
        self.chrome.drag(self.at(0.25, 0.25), self.at(0.5, 0.75))
        self.chrome.wait("document.getElementById('studiosaved').textContent === 'Not saved'")
        self.chrome.press("d")
        self.chrome.wait("document.getElementById('message').textContent.includes('not saved yet')")
        self.assertEqual(self.chrome.run("[document.getElementById('studioname').textContent, location.hash.split('/')[2]]"), ["frame-1.png", self.image])
        self.chrome.run("window.fetch = window.realFetch; document.getElementById('studioretry').click()")
        self.assertEqual(len(self.saved()), 1)

    def test_a_conflict_is_shown_and_reloading_ends_it(self):
        row = self.draw_box()
        self.change(self.save(row, box={**studio_tests.BOX, "bbox_cx": 0.7}))
        self.chrome.press("ArrowRight")
        self.chrome.wait("document.getElementById('studioproblemtext').textContent.includes('Someone else')")
        self.assertTrue(self.chrome.run("document.getElementById('studioretry').hidden"))
        self.chrome.run("document.getElementById('studioreload').click()")
        self.assertEqual(self.saved()[0]["bbox_cx"], 0.7)

    def test_points_make_a_mask_that_can_be_corrected(self):
        self.chrome.press("i")
        self.chrome.click(*self.at(0.3, 0.3))
        self.chrome.wait("!document.getElementById('studiokeep').disabled")
        self.assertEqual(self.saved(), [])  # A preview is not saved.
        self.chrome.press("Enter")
        self.chrome.wait("document.querySelectorAll('#studiolist li').length === 1")
        row = self.saved()[0]
        self.assertEqual((row["source"], row["status"]), ("sam2", "draft"))
        self.chrome.run("document.getElementById('studioimprove').click()")
        self.chrome.wait("!document.getElementById('studiokeep').disabled")
        self.chrome.click(*self.at(0.7, 0.5), button="right")
        self.chrome.wait("!document.getElementById('studiokeep').disabled")
        self.chrome.press("Enter")
        self.chrome.wait("document.getElementById('studioassistactions').hidden")
        better = self.saved()
        self.assertEqual([item["annotation_id"] for item in better], [row["annotation_id"]])
        self.assertLess(better[0]["bbox_width"], row["bbox_width"])
        self.chrome.press("z", CONTROL)
        self.assertEqual(self.saved()[0]["mask_relative_path"], row["mask_relative_path"])

    def test_categories_and_visibility(self):
        self.draw_box()
        self.chrome.run("document.getElementById('studioadd').click(); document.querySelector('#dialogfields input').value = 'missing'; document.getElementById('dialogok').click()")
        self.chrome.wait("document.querySelectorAll('#studioclasses li').length === 2 && !document.getElementById('dialog').open")
        self.chrome.press("2")  # Still drawing: this is for the next box.
        self.assertEqual(self.draw_box((0.6, 0.25), (0.8, 0.75))["class_name"], "missing")
        self.assertEqual(self.saved()[0]["class_name"], "present")
        self.chrome.press("z", CONTROL)
        self.chrome.press("v")
        self.chrome.click(*self.at(0.375, 0.5))
        self.chrome.press("2")
        self.assertEqual(self.saved()[0]["class_name"], "missing")
        self.chrome.press("1")
        self.assertEqual(self.saved()[0]["class_name"], "present")
        self.chrome.run("document.getElementById('studiorename').click(); document.querySelector('#dialogfields input').value = 'fitted'; document.getElementById('dialogok').click()")
        self.chrome.wait("document.querySelector('#studiolist .name').textContent === 'fitted'")
        self.chrome.run("document.querySelector('#studioclasses li button.link').click()")
        self.chrome.press("Escape")
        self.chrome.click(*self.at(0.375, 0.5))  # A hidden annotation cannot be selected.
        self.assertTrue(self.chrome.run("document.getElementById('studioselected').hidden"))

    def test_without_the_model_only_its_tools_are_off(self):
        studio_tests.engine.checkpoint_path = Path("/nonexistent/model.pt")
        self.look(self.image)
        self.assertEqual(self.chrome.run("[...document.querySelectorAll('[data-tool]')].filter(item => item.disabled).map(item => item.dataset.tool)"), ["include", "exclude", "area"])
        self.assertIn("by hand", self.chrome.run("document.getElementById('studioassisttext').textContent"))
        self.assertEqual(self.draw_box()["status"], "draft")

    def test_an_operator_cannot_edit(self):
        self.draw_box()
        self.sign_in("operator", "operator123")
        self.chrome.click(*self.at(0.375, 0.5))
        self.assertFalse(self.chrome.run("document.getElementById('studioselected').hidden"))
        self.assertTrue(self.chrome.run("document.getElementById('studioactions').hidden && document.getElementById('studioreviewactions').hidden"))
        self.chrome.press("Delete")
        self.chrome.press("b")
        self.chrome.drag(self.at(0.6, 0.2), self.at(0.9, 0.4))
        time.sleep(0.9)
        self.assertEqual(self.rows("SELECT COUNT(*) FROM annotations"), [(1,)])

    def text(self, name):
        return self.chrome.run(f"document.getElementById('{name}').innerText")

    def press_button(self, name):
        self.chrome.run(f"document.getElementById('{name}').click()")

    def answer(self, text=None):
        """Fills in and sends the open dialog."""
        self.chrome.wait("document.getElementById('dialog').open")
        if text is not None:
            self.chrome.run(f"document.querySelector('#dialogfields textarea').value = {text!r}")
        self.press_button("dialogok")
        self.chrome.wait("!document.getElementById('dialog').open")

    def test_the_platform_opens_first_and_signs_in(self):
        self.chrome.run("fetch('/auth/logout', {method:'POST'}).then(answer => answer.status)")
        self.chrome.open("about:blank")
        self.chrome.open(self.address + "/")
        self.chrome.wait("location.pathname === '/platform' && !document.getElementById('signin').hidden")
        self.assertEqual(self.chrome.run("[...signinname.options].map(item => item.value)"), ["", "admin", "maintenance", "operator"])
        # Neither a name from another site nor a password the browser filled in stays.
        self.chrome.run("signinname.value = 'someone@example.com'; signinpassword.value = 'other'; signinname.value = 'operator'; signinname.onchange()")
        self.assertEqual(self.chrome.run("[signinname.value, signinpassword.value]"), ["operator", ""])
        enter = "(password => { signinname.value = 'admin'; signinpassword.value = password; signinform.requestSubmit(); })"
        self.chrome.run(f"{enter}('wrong')")
        self.chrome.wait("document.getElementById('message').className.includes('error') && !!document.getElementById('message').textContent")
        self.assertFalse(self.chrome.run("document.getElementById('signin').hidden"))
        self.chrome.errors.clear()  # The browser reports the refused sign-in.
        self.chrome.run(f"{enter}('admin123')")
        self.chrome.wait("document.getElementById('signin').hidden && document.getElementById('user').textContent === 'admin' && !document.getElementById('view-dashboard').hidden")
        self.assertEqual(self.chrome.run("[document.querySelector('.topbar a.button').getAttribute('href'), document.getElementById('message').hidden]"), ["/station", True])

    def test_change_the_password_and_sign_out(self):
        users = Path(os.environ["AIE_USERS_FILE"])
        self.addCleanup(users.write_bytes, users.read_bytes())
        self.chrome.open(f"{self.address}/platform#account")
        self.chrome.wait("!document.getElementById('view-account').hidden && document.getElementById('accountname').textContent === 'admin'")
        enter = "((old, first, second) => { passwordcurrent.value = old; passwordnew.value = first; passwordagain.value = second; passwordform.requestSubmit(); })"
        self.chrome.run(f"{enter}('admin123', 'long enough 1', 'long enough 2')")
        self.chrome.wait("document.getElementById('message').textContent.includes('not the same')")
        self.chrome.run(f"{enter}('admin123', 'long enough 1', 'long enough 1')")
        self.chrome.wait("document.getElementById('message').textContent.startsWith('Your password was changed')")
        self.assertEqual(self.chrome.run("[passwordcurrent.value, passwordnew.value]"), ["", ""])
        self.press_button("signout")
        self.chrome.wait("!document.getElementById('signin').hidden && !!window.signinform.onsubmit")
        next_one = self.login("maintenance", "maint123")  # The project is free for the next user.
        self.assertEqual(next_one.post("/projects/open", json={"projectId": self.project["projectId"]}).status_code, 200)
        next_one.post("/projects/close", json={})
        self.chrome.run("signinname.value = 'admin'; signinpassword.value = 'long enough 1'; signinform.requestSubmit()")
        self.chrome.wait("document.getElementById('signin').hidden && document.getElementById('user').textContent === 'admin'")

    def test_send_back_comment_and_correct(self):
        self.draw_box()
        self.chrome.press("c")
        self.answer("Too wide <b>here</b>")
        self.chrome.wait("document.getElementById('studiofacts').textContent.startsWith('Needs correction')")
        self.chrome.wait("document.getElementById('studiohistory').innerText.includes('Too wide <b>here</b>')")
        self.press_button("studiocomment")
        self.answer("Left edge")
        self.chrome.wait("document.getElementById('studiohistory').innerText.includes('Left edge')")
        self.press_button("studioimagereturn")
        self.answer("Clip missing")
        self.chrome.wait("document.getElementById('studioflag').innerText.includes('Clip missing')")
        self.press_button("studioimagereopen")
        self.chrome.wait("document.getElementById('studioflag').hidden")
        self.chrome.press("v")
        self.chrome.press("ArrowRight")
        self.chrome.wait("document.getElementById('studiofacts').textContent.startsWith('Needs review')")
        self.assertFalse(self.saved()[0]["needs_correction"])

    def test_review_many_images(self):
        self.draw_box()
        self.chrome.open(f"{self.address}/platform#review/{self.dataset['dataset_id']}")
        self.chrome.wait("!document.getElementById('review').hidden && document.querySelectorAll('#reviewimages polygon').length === 1")
        self.assertTrue(self.chrome.run("document.getElementById('reviewaccept').disabled"))
        self.press_button("reviewall")
        self.press_button("reviewaccept")
        self.answer()
        self.chrome.wait("document.getElementById('message').textContent.startsWith('Accepted 1 annotation on 1 image.')")
        self.assertEqual(self.text("reviewnone"), "Nothing is waiting for review.")
        self.assertEqual(self.saved_station()["status"], "accepted")
        self.chrome.run("const s = document.getElementById('reviewstate'); s.value = 'reviewed'; s.onchange()")
        self.chrome.wait("!!document.querySelector('#reviewimages .preview')")
        self.chrome.run("document.querySelector('#reviewimages .preview').click()")
        self.ready(1)
        self.assertEqual(self.chrome.run("document.getElementById('studiofilter').value"), "reviewed")

    def test_the_steps_lead_from_samples_to_training(self):
        import test_auto_annotation as auto_tests

        case = auto_tests.JobTests("test_the_steps_follow_the_work")
        case.setUp()
        self.addCleanup(case.doCleanups)
        dataset = case.dataset["dataset_id"]
        self.chrome.run(f"fetch('/projects/open', {{method:'POST', headers:{{'Content-Type':'application/json'}}, body:JSON.stringify({{projectId:'{case.project['projectId']}'}})}})")
        self.chrome.open("about:blank")
        self.chrome.open(f"{self.address}/platform#auto/{dataset}")
        self.chrome.wait("!document.getElementById('autobody').hidden && document.querySelectorAll('#steps a').length === 7")
        names = "[...document.querySelectorAll('#steps b')].map(item => item.firstChild.textContent)"
        self.assertEqual(self.chrome.run(names), ["Upload dataset", "Annotate by hand", "Auto annotate", "Review", "Download", "Train model", "Use model"])
        self.assertEqual(self.chrome.run("document.querySelector('#steps [aria-current]').title"), "Auto annotate")
        self.assertTrue(self.chrome.run("document.getElementById('autostart').disabled"))
        # The dashboard shows the same steps as a bar.
        bar = self.chrome.run("[document.querySelectorAll('#continuetrack i').length, document.querySelectorAll('#continuetrack i.done').length, document.querySelectorAll('#continuetrack i.now').length]")
        done = self.chrome.run("document.querySelectorAll('#steps .done').length")
        self.assertEqual(bar, [7, done, 1])
        self.assertEqual(self.chrome.run("document.querySelector('#continuetrack span').textContent"), f"{done} of 7 steps done")
        self.chrome.run("location.hash = '#dashboard'")
        self.chrome.wait("[...document.querySelectorAll('#continuephotos img')].some(item => item.naturalWidth)")
        # Another dataset brings its own photos.
        pick = "(id => { const s = document.getElementById('flowdataset'); s.value = id || [...s.options].find(item => item.value !== '%s').value; s.onchange(); })" % dataset
        shown = "[...document.querySelectorAll('#continuephotos img')].map(item => item.getAttribute('src')).join()"
        own = self.chrome.run(shown)
        self.chrome.run(f"{pick}('')")
        self.chrome.wait(f"{shown} !== '{own}'")
        self.chrome.run(f"{pick}('{dataset}')")
        self.chrome.wait(f"{shown} === '{own}'")
        # Controls have one height, and those in a row stand on one line.
        for page, group in (("datasets", "#view-datasets .filters"), (f"dataset/{dataset}", "#imagefilters"), (f"dataset/{dataset}", "#view-dataset > .actions"), (f"export/{dataset}", "#view-export .fields")):
            self.chrome.run(f"location.hash = '#{page}'")
            boxes = f"[...document.querySelectorAll('{group} :is(select, input:not([type=checkbox]), .button)')].map(item => item.getBoundingClientRect()).filter(box => box.width)"
            self.chrome.wait(f"{boxes}.length > 1")
            self.assertEqual(self.chrome.run(f"[...new Set({boxes}.map(box => Math.round(box.height)))]"), [42], group)
            self.assertEqual(self.chrome.run(f"new Set({boxes}.map(box => Math.round(box.top))).size"), 1, group)
        for index in (0, 3, 6):
            case.sample(index)
        self.chrome.open("about:blank")
        self.chrome.open(f"{self.address}/platform#auto/{dataset}")
        self.chrome.wait("!document.getElementById('autobody').hidden && !document.getElementById('autostart').disabled")
        self.press_button("autostart")
        self.chrome.wait("!document.getElementById('autoresult').hidden && document.getElementById('autotext').textContent === 'Every photo has annotations.'")
        self.press_button("autoreview")
        self.chrome.wait("!document.getElementById('review').hidden && document.querySelectorAll('#reviewimages polygon').length === 16")
        self.press_button("reviewall")
        self.press_button("reviewaccept")
        self.chrome.wait("document.getElementById('dialog').open")
        self.assertIn("SAM2 made 10 of them", self.text("dialog"))
        self.answer()
        self.chrome.wait("document.getElementById('message').textContent.startsWith('Accepted 16 annotations on 8 images.')")
        self.chrome.wait("document.getElementById('flownext').textContent === 'Next: Download' && !document.getElementById('flownext').className.includes('quiet')")
        case.sql("UPDATE images SET split = 'capture' WHERE dataset_id = ?", dataset)  # As after an upload of plain photos.
        self.press_button("flownext")
        self.chrome.wait("!document.getElementById('exportstart').disabled")
        self.chrome.run("document.querySelector('[name=exportformat][value=yolo]').click()")
        self.chrome.wait("document.getElementById('exportnotes').innerText.includes('8 images left out: not divided') && document.getElementById('exportstart').disabled")
        self.chrome.run("document.querySelector('#exportnotes button').click()")
        self.chrome.wait("!document.getElementById('exportstart').disabled")
        self.press_button("exportstart")
        self.chrome.wait("document.querySelector('#exportrows .badge')?.textContent === 'Ready' && !document.getElementById('flownext').className.includes('quiet')")
        self.press_button("flownext")
        self.chrome.wait("!document.getElementById('trainingprepare').hidden && !document.getElementById('prepare').disabled")
        case.sql("UPDATE images SET split = 'train' WHERE dataset_id = ?", dataset)
        self.press_button("prepare")
        self.chrome.wait("document.getElementById('dialog').open")
        self.assertIn("no validation and no test photos", self.text("dialog"))
        self.answer()
        self.chrome.wait("!document.getElementById('trainingform').hidden && document.querySelectorAll('#trainmethods button').length === 4")
        self.assertIn("version v1", self.text("message"))
        self.assertEqual(self.chrome.run("document.getElementById('trainversion').selectedOptions.length"), 1)

    def test_export_a_dataset(self):
        self.draw_box()
        self.chrome.open(f"{self.address}/platform#export/{self.dataset['dataset_id']}")
        self.chrome.wait("document.getElementById('exportnotes').innerText.includes('nothing to export')")
        self.assertTrue(self.chrome.run("document.getElementById('exportstart').disabled"))
        self.assertIn("not completely reviewed", self.text("exportnotes"))
        self.client.post(f"/annotation/annotations/{self.saved_station()['annotation_id']}/accept")
        self.chrome.run("document.querySelector('[name=exportformat][value=yolo]').click()")
        self.chrome.wait("!document.getElementById('exportstart').disabled")
        self.assertIn("no validation images", self.text("exportnotes"))
        self.assertTrue(self.chrome.run("document.getElementById('exportonefilelabel').hidden"))
        self.press_button("exportstart")
        self.chrome.wait("document.querySelector('#exportrows .badge')?.textContent === 'Ready'")
        size = self.chrome.run("fetch(document.querySelector('#exportrows a').href).then(answer => answer.blob()).then(file => file.size)")
        self.assertGreater(size, 100)
        self.chrome.run("[...document.querySelectorAll('#exportrows button')].find(item => item.textContent === 'Delete file').click()")
        self.answer()
        self.chrome.wait("document.querySelector('#exportrows .badge').textContent === 'File deleted'")

    def test_follow_a_training(self):
        import test_training_runs as training_tests

        case = training_tests.WorkerTests("test_a_run_from_start_to_model")
        case.setUp()
        self.addCleanup(case.doCleanups)
        case.plan(seconds=0.3)
        self.project = case.project
        self.chrome.run(f"fetch('/projects/open', {{method:'POST', headers:{{'Content-Type':'application/json'}}, body:JSON.stringify({{projectId:'{case.project['projectId']}'}})}})")
        self.chrome.open("about:blank")
        self.chrome.open(f"{self.address}/platform#training")
        self.chrome.wait("!document.getElementById('trainingform').hidden && !document.getElementById('trainnotes').innerText.includes('undefined') && !!document.getElementById('trainfacts').textContent")
        self.assertIn("1 image for training", self.text("trainfacts"))
        self.assertIn("batch size is larger", self.text("trainnotes"))
        choose = "(value => { const box = document.getElementById('trainfamily'); box.value = value; box.dispatchEvent(new Event('input')); })"
        read = "[document.getElementById('trainsize').value, document.getElementById('trainrate').value, document.getElementById('trainschedule').value]"
        self.assertEqual(self.chrome.run(f"{choose}('yolo11'); {read}"), ["yolo11n", "0.001667", "linear"])
        self.assertEqual(self.chrome.run(f"{choose}('dfine'); {read}"), ["dfine_s", "0.0002", "constant"])
        size = "(value => { const box = document.getElementById('trainimage'); box.value = value; box.dispatchEvent(new Event('input')); return document.getElementById('trainbatch').value; })"
        self.assertEqual(self.chrome.run(f"{size}(2448)"), "1")
        self.assertIn("Whole camera photos", self.text("trainnotes"))
        self.assertEqual(self.chrome.run(f"{size}(640)"), "8")
        self.chrome.run(f"{size}(2448); document.getElementById('trainepochs').value = 5")
        self.press_button("trainstart")
        self.chrome.wait("location.hash.startsWith('#run/') && document.getElementById('runstatus').textContent === 'Waiting'")
        thread = case.working()
        self.chrome.wait("document.getElementById('runstatus').textContent === 'Training' && !document.getElementById('runcharts').hidden")
        self.chrome.wait("document.getElementById('runstatus').textContent === 'Finished'")
        thread.join(20)
        self.assertIn("5 of 5 epochs", self.text("runprogress"))
        self.assertIn("2448 × 2048", self.text("runsettings"))
        self.assertEqual(self.chrome.run("[document.querySelectorAll('#accuracychart .line').length, document.querySelectorAll('#epochrows tr').length, document.getElementById('runmodel').hidden]"), [2, 5, False])

    def test_register_evaluate_and_activate_a_model(self):
        import test_model_evaluation as model_tests

        case = model_tests.EvaluationTests("test_measure_a_model")
        case.setUp()
        self.addCleanup(case.doCleanups)
        job, other = case.trained(), case.model("Other")
        case.evaluated(other)
        self.project = case.project
        self.chrome.run(f"fetch('/projects/open', {{method:'POST', headers:{{'Content-Type':'application/json'}}, body:JSON.stringify({{projectId:'{case.project['projectId']}'}})}})")
        self.chrome.open("about:blank")
        self.chrome.open(f"{self.address}/platform#run/{job}")
        self.chrome.wait("!document.getElementById('runregister').hidden")
        self.press_button("runregister")
        self.answer()
        self.chrome.wait("location.hash.startsWith('#model/') && document.getElementById('evaluatephotos').options.length === 3")
        self.assertEqual(self.text("modelname"), "Set D-FINE Small, version 1")
        self.press_button("evaluatestart")
        self.chrome.wait("location.hash.startsWith('#evaluation/') && document.getElementById('evaluationstatus').textContent === 'Waiting'")
        thread = case.working()
        self.chrome.wait("document.getElementById('evaluationstatus').textContent === 'Finished' && document.querySelectorAll('#evaluationphotos .mark.right').length === 1")
        thread.join(20)
        self.assertIn("1 of 1 found are right", self.text("evaluationfound"))
        self.chrome.wait("document.getElementById('evaluationbeside').options.length === 2")
        self.chrome.run("const c = document.getElementById('evaluationconfidence'); c.value = 0.95; c.oninput(); c.onchange()")
        self.chrome.wait("document.querySelectorAll('#evaluationphotos .mark.missed').length === 1")
        self.chrome.run("const b = document.getElementById('evaluationbeside'); b.selectedIndex = 1; b.onchange()")
        self.chrome.wait("document.querySelectorAll('#evaluationphotos svg').length === 2")
        self.chrome.run("document.querySelector('#evaluationphotos .open').click()")
        self.assertIn("missed", self.chrome.run("document.querySelector('#photolarge .marktext').textContent"))
        self.press_button("photoclose")
        self.chrome.run("document.getElementById('evaluationmodel').click()")
        self.chrome.wait("!document.getElementById('modelactivate').hidden")
        from runtime import project_model

        address = self.chrome.run("location.href")
        with patch.object(project_model, "refusal", return_value="It never saw a missing part."):
            self.chrome.open(f"{self.address}/platform#models")
            self.chrome.wait("document.querySelectorAll('#modelrows tr').length > 0")
            self.chrome.open(address)
            self.chrome.wait("document.getElementById('modeluse').textContent === 'This model must not inspect. It never saw a missing part.'")
            self.assertTrue(self.chrome.run("document.getElementById('modelactivate').hidden"))
        self.chrome.open(f"{self.address}/platform#models")
        self.chrome.wait("document.getElementById('view-model').hidden")
        self.chrome.open(address)
        self.chrome.wait("!document.getElementById('modelactivate').hidden")
        self.press_button("modelactivate")
        self.chrome.wait("document.getElementById('dialog').open")
        self.chrome.run("document.querySelector('#dialogfields input').value = 'Best one'")
        self.answer()
        self.chrome.wait("document.getElementById('modelstatus').textContent === 'Active'")
        self.chrome.open(f"{self.address}/platform#models")
        self.chrome.wait("document.getElementById('activename').textContent === 'Set D-FINE Small, version 1' && document.querySelectorAll('#comparerows tr').length === 2")
        # One photo of a complete scooter for each camera.
        self.assertEqual(self.chrome.run("[...document.querySelectorAll('#expectedrows tr')].map(row => row.children[2].textContent)"), ["Not set"] * 6)
        self.chrome.run("document.querySelectorAll('#expectedrows a')[3].click()")
        self.chrome.wait("document.getElementById('expectedname').textContent === 'Expected parts: Top R2 (rear)' && !document.getElementById('view-expected').hidden")
        self.chrome.run("location.reload()")  # The current dataset is chosen at once, also after a reload.
        self.chrome.wait("document.querySelectorAll('#expectedimages input').length === 3 && document.getElementById('expecteddataset').selectedIndex === 1")
        self.assertTrue(self.chrome.run("document.getElementById('expectedpreview').hidden"))
        self.chrome.run("document.querySelector('#expectedimages input').click()")
        self.chrome.wait("document.querySelectorAll('#expectedphoto .mark').length === 1 && document.querySelector('#expectedphoto img').naturalWidth > 0")
        self.press_button("expectedsave")
        self.chrome.wait("!document.getElementById('view-models').hidden && document.querySelectorAll('#expectedrows tr')[3]?.children[2].textContent === '1 part'")
        said = self.chrome.run("Platform.expected.warning({TOP:{R2:{}}, LHS:{R1:{}, R2:{}}})")
        self.assertTrue("not set for: Right." in said and "Not set yet: Top R1." in said, said)
        self.chrome.run("document.querySelector('#expectedrows button').click()")
        self.answer()
        self.chrome.wait("document.querySelectorAll('#expectedrows tr')[3]?.children[2].textContent === 'Not set'")

    def test_the_station_shows_which_model_inspects(self):
        import test_production_integration as production

        if not production.READY:
            self.skipTest("No station model or photos")
        case = production.StationModelTests("test_the_active_model_inspects")
        case.setUp()
        self.addCleanup(case.doCleanups)
        name = "<img src=x onerror=window.taken=1>"
        model = case.package(name, ("ABSENT", name))
        self.chrome.run(f"fetch('/projects/open', {{method:'POST', headers:{{'Content-Type':'application/json'}}, body:JSON.stringify({{projectId:'{case.project['projectId']}'}})}})")
        help_text = "document.getElementById('analyzeHelp').textContent"
        for active in (False, True):
            if active:
                case.choose(model)
            self.chrome.open("about:blank")
            self.chrome.open(f"{self.address}/station")
            self.chrome.wait("typeof openAnalyze === 'function' && !!currentUser")
            self.chrome.run("openAnalyze('dfine')")
            self.chrome.wait(f"{help_text}.includes({'the active model of this project, ' + name if active else 'the station model best_stg1.pth'!r})")
        self.chrome.run(f"lastAnalyzeFile = '{case.photo}'; runAnalyze()")
        self.chrome.wait(f"document.getElementById('imgMeta').textContent.includes({name + ', version 1'!r}) && document.querySelectorAll('#partTable tr').length > 0", 30)
        self.assertIn(name, self.text("partTable"))
        self.assertIn("expected parts not set", self.text("imgMeta"))
        self.assertFalse(self.chrome.run("!!window.taken || !!document.querySelector('#imgMeta img, #partTable img, #analyzeHelp img')"))
        self.chrome.open("about:blank")
        self.chrome.open(f"{self.address}/platform#models")
        self.chrome.wait("document.getElementById('activeuse').textContent.startsWith('D-FINE inspection uses this model')")
        self.assertIn("Expected parts are not set for: Left, Top, Right.", self.text("activeuse"))
        case.expect("LHS", [{"name": "ABSENT", "box": [place, .02, .01, .01]} for place in (.02, .98)], .01, "R2")
        self.chrome.open(f"{self.address}/station")
        self.chrome.wait("typeof openAnalyze === 'function' && !!currentUser")
        self.chrome.run("openAnalyze('dfine')")
        self.chrome.run(f"lastAnalyzeFile = '{case.photo}'; runAnalyze()")
        self.chrome.wait("document.getElementById('imgMeta').textContent.includes('fits neither R1 nor R2')", 30)
        self.assertEqual(self.text("imgBanner"), "FAIL")

    def test_the_station_screen_still_draws(self):
        self.chrome.open(self.address + "/station")
        self.chrome.run(f"""(async () => {{ await fetch('/auth/me'); showScreen('annotate'); await annRefresh(); await annSelectDataset('{self.dataset['dataset_id']}');
            await annOpenImage('{self.image}'); }})()""")
        self.chrome.wait("annImage && annImage.naturalWidth")
        time.sleep(0.2)
        self.chrome.run("document.getElementById('annCanvas').scrollIntoView({block:'center'}); annFit(); 1")
        self.stage = self.chrome.run("(() => { const r = document.getElementById('annCanvas').getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; })()")
        self.chrome.drag(self.at(0.25, 0.25), self.at(0.5, 0.75))
        self.chrome.run("annSave()")
        self.near(self.saved_station(), 0.375, 0.5, 0.25, 0.5)
        self.chrome.run("annZoom(2); annZoomToBox(); annFit(); 1")
        self.chrome.click(*self.at(0.375, 0.5))
        self.assertEqual(self.chrome.run("annSelected"), 0)

    def saved_station(self):
        return self.client.get(f"/annotation/images/{self.image}/studio").get_json()["annotations"][0]


if __name__ == "__main__":
    unittest.main()
