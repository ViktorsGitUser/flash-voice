"""Hand-written readings of services/tinyvoca/g2p_de.py (EXCEPTIONS, ENGLISH). They are looked up before the
letter-to-sound model, so this runs without apptor-g2p-de.onnx.

    PYTHONPATH=services python -m unittest discover -s tests
"""
import unittest

from tinyvoca import g2p_de


def said(word, austrian=False):
    return " ".join(u + {0: "", 1: "ˈ", 2: "ˌ"}[s] for u, s in g2p_de.word(word, austrian))


class Words(unittest.TestCase):
    def test_german_words(self):
        self.assertEqual(said("Melange"), "m eː l ɔˈ ŋ ʃ")
        self.assertEqual(said("Melangen"), "m eː l ɔˈ ŋ ʃ ə n")
        self.assertEqual(said("Legende"), "l eː ɡ ɛˈ n d ə")
        self.assertEqual(said("Milchschaum"), "m ɪˈ l ç ʃ aʊˌ m")

    def test_any_case(self):
        for written in ("Musiker", "musiker", "MUSIKER"):
            self.assertEqual(said(written), "m uːˈ z ɪ k ɜ")
        for written in ("WordPress", "Wordpress", "wordpress"):
            self.assertEqual(said(written), "v œˈ ɐ t p r ɛ s")

    def test_austrian_accent_keeps_them(self):
        self.assertEqual(said("Melange", austrian=True), "m eː l ɔˈ ŋ ʃ")
        self.assertEqual(said("Musiker", austrian=True), "m uːˈ s ɪ k ɜ")   # s is voiceless in the Austrian accent

    def test_technical_terms(self):
        self.assertEqual(said("iOS"), "aɪ oː ɛˈ s")
        self.assertEqual(said("macOS"), "m ɛˈ k oː ɛˌ s")
        self.assertEqual(said("App"), "ɛˈ p")
        self.assertEqual(said("PDF"), "p eː d eː ɛˈ f")
        self.assertEqual(said("E-Mail"), "iːˈ m eː l")
        self.assertEqual(said("Wi-Fi"), said("WiFi"))

    def test_units(self):
        self.assertEqual(said("MB"), said("Megabyte"))
        self.assertEqual(said("GB"), said("Gigabyte"))
        self.assertEqual(said("KB"), said("Kilobyte"))
        self.assertEqual(said("TB"), said("Terabyte"))

    def test_every_reading_has_one_main_stress(self):
        for table in (g2p_de.EXCEPTIONS, g2p_de.ENGLISH, g2p_de.AUSTRIAN):
            for written, phones in table.items():
                self.assertEqual(phones.count("ˈ"), 1, written)


if __name__ == "__main__":
    unittest.main()
