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
                self.assertEqual(errors, [])
                self.assertTrue(
                    page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                )
            finally:
                browser.close()
