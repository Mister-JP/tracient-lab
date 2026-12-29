"""Optional offline Chromium check. Install Playwright separately on the review machine."""

from unittest.mock import patch
from unittest import TestCase, skipUnless
from importlib.util import find_spec
from . import test_pipeline


@skipUnless(find_spec("playwright"), "requires Playwright with local Chromium")
class FailurePage(TestCase):
    def test_unfinished_measurements_render(self):
        from playwright.sync_api import sync_playwright

        fixture = test_pipeline.Study()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        with patch("lab.experiment._restore", side_effect=RuntimeError("read failed")):
            with self.assertRaises(RuntimeError):
                fixture.start()
        with sync_playwright() as p:
            browser = p.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 390, "height": 780})
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto((fixture.out / "fit/index.html").as_uri())
                self.assertIn("batches completed", page.locator("main").inner_text())
                self.assertIn("UNKNOWN", page.locator("main").inner_text())
                page.get_by_text("Scores at the end of each epoch").click()
                original = test_pipeline.r.read
                for probe in ("probe-0.json", "probe-1.json"):

                    def interrupt(path):
                        if path.name == probe:
                            raise OSError("cannot read probe")
                        return original(path)

                    fixture.out = fixture.dir / probe[:-5]
                    with patch.object(test_pipeline.r, "read", side_effect=interrupt):
                        with self.assertRaises(OSError):
                            fixture.start()
                    page.goto((fixture.out / "fit/index.html").as_uri())
                    body = page.locator("body").inner_text()
                    for phrase in (
                        "UNKNOWN",
                        "cannot read probe",
                        "Checkpoint comparison unavailable",
                        "Run configuration and progress",
                        "Artifact manifest",
                        "reproducibility",
                        "batches completed",
                    ):
                        self.assertIn(phrase, body)
                    self.assertNotIn("partial evidence.", body)
                    self.assertEqual(errors, [])
                rejected = test_pipeline.Study()
                self.addCleanup(rejected.doCleanups)
                rejected.setUp()
                bad = test_pipeline.consent(rejected.package)
                bad["authorized"] = False
                with self.assertRaises(ValueError):
                    rejected.start(bad)
                page.goto((rejected.out / "fit/index.html").as_uri())
                self.assertIn("permission or plan", page.locator("main").inner_text())
                with (
                    self.assertRaisesRegex(RuntimeError, "cancelled"),
                    test_pipeline.r.Window(rejected.dir / "open", "fit") as win,
                ):
                    page.goto((win.folder / "index.html").as_uri())
                    self.assertIn("In progress", page.locator("main").inner_text())
                    self.assertIn("UNKNOWN", page.locator("main").inner_text())
                    raise RuntimeError("cancelled")
                self.assertEqual(errors, [])
                self.assertTrue(
                    page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                )
            finally:
                browser.close()
