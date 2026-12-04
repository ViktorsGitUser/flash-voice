"""Dates, ordinals, Roman numerals and euro amounts as they are said (services/tinyvoca/dates_de.py), and what
normalize_de makes of them. Needs num2words, no model.

    PYTHONPATH=services python -m unittest discover -s tests
"""
import unittest

from tinyvoca.dates_de import sentences, speak_amounts, speak_dates
from tinyvoca.normalize_de import normalize, prepare

DATES = {
    "Von der Redaktion, 3. März 2024": "Von der Redaktion, dritter März zwanzig vierundzwanzig",
    "Am 3. März 2024 war es kalt.": "Am dritten März zwanzig vierundzwanzig war es kalt.",
    "Das war der 3. März.": "Das war der dritte März.",
    "Am 03.03.2024 war es kalt.": "Am dritten März zwanzig vierundzwanzig war es kalt.",
    "Vom 3. März bis zum 31. Oktober ist das Museum täglich ab 9:00 geöffnet.":
        "Vom dritten März bis zum einunddreißigsten Oktober ist das Museum täglich ab 9:00 geöffnet.",
    "Am 24. Dezember 2025 um 18:30 Uhr kostet der Eintritt 12,50 Euro.":
        "Am vierundzwanzigsten Dezember zwanzig fünfundzwanzig um 18:30 Uhr kostet der Eintritt 12,50 Euro.",
    "Seit 2011 gibt es das.": "Seit zwanzig elf gibt es das.",
    # not a year: a quantity, or before 2010
    "Im Jahr 1999 kamen 2500 Gäste, 2024 waren es 1234567, und -5 Grad sind 3,14 Mal kälter.":
        "Im Jahr 1999 kamen 2500 Gäste, zwanzig vierundzwanzig waren es 1234567, und -5 Grad sind 3,14 Mal kälter.",
    "Es kamen 2024 Besucher, rund 2030, und es kostet 2024 €.": "Es kamen 2024 Besucher, rund 2030, und es kostet 2024 €.",
    "Am 32.13.2024 beim 3. Maier": "Am 32.13.2024 beim dritten Maier",   # no such date; Maier is not the month Mai
}
ORDINALS = {
    "Der 2. Bezirk ist groß.": "Der zweite Bezirk ist groß.",
    "Dr. Müller wohnt in der Gumpendorfer Str. 5 im 6. Bezirk.": "Dr. Müller wohnt in der Gumpendorfer Str. 5 im sechsten Bezirk.",
    "Im 19. Jahrhundert war das anders.": "Im neunzehnten Jahrhundert war das anders.",
    "Wir saßen in der 2. Reihe.": "Wir saßen in der zweiten Reihe.",
    "Wien, 1. Bezirk": "Wien, erster Bezirk",
    "7. Bezirk, 2. Stiege, 3. Kapitel": "7. Bezirk, zweite Stiege, drittes Kapitel",   # a number that opens the text stays
    "Am 2. und 3. Tag der 4. Runde war es knapp.": "Am zweiten und dritten Tag der vierten Runde war es knapp.",
    "Das war sein 1. Tor.": "Das war sein erstes Tor.",
    "Er war 12. Dann ging er.": "Er war 12. Dann ging er.",
}
ROMANS = {
    "Franz Joseph I. regierte lange.": "Franz Joseph der erste regierte lange.",
    "Unter Kaiser Karl VI. wurde gebaut.": "Unter Kaiser Karl dem sechsten wurde gebaut.",
    "Das Schloss war für Ludwig XIV. gebaut.": "Das Schloss war für Ludwig den vierzehnten gebaut.",
    "Elisabeth II. war Königin.": "Elisabeth die zweite war Königin.",
    "Er sprach mit Elisabeth II. lange.": "Er sprach mit Elisabeth der zweiten lange.",
    "Die Zeit Karls VI. war lang.": "Die Zeit Karls des sechsten war lang.",
    "Wien, I. Bezirk": "Wien, erster Bezirk",
    "Siehe Kapitel IV, Band II und Teil III.": "Siehe Kapitel vier, Band zwei und Teil drei.",
    "Vitamin C, Plan B und Generation X.": "Vitamin C, Plan B und Generation X.",
}
AMOUNTS = {
    "Du hast 42,50 € bezahlt, der Rest kostet EUR 12,90 oder €3,99; insgesamt 1.234,50 € statt 1.300,- €, und nur 42 EUR.":
        "Du hast 42,50 € bezahlt, der Rest kostet 12,90 € oder 3,99 €; insgesamt 1234,50 € statt 1300 €, und nur 42 €.",
    "Ein Kaugummi kostet 0,50 €, eine Briefmarke € 0,95, ein Zuckerl 0,05 Euro und eines 0,01 €.":
        "Ein Kaugummi kostet 50 Cent, eine Briefmarke 95 Cent, ein Zuckerl 5 Cent und eines ein Cent.",
    "12,– € und 3,5 km, 12,345 € und 0,00 €": "12 € und 3,5 km, 12,345 € und 0,00 €",
}
SPOKEN = {   # the whole way: prepare, then normalize
    "€ 42,50": "zweiundvierzig Euro fünfzig",
    "EUR 42,50": "zweiundvierzig Euro fünfzig",
    "1.250,00 €": "tausendzweihundertfünfzig Euro",
    "1,05 Euro": "ein Euro fünf",
    "1 €": "ein Euro",
    "0,99 €": "neunundneunzig Cent",
    "21 Euro": "einundzwanzig Euro",
    "am 3.3.2024": "am dritten März zwanzig vierundzwanzig",
    "der 2. Bezirk": "der zweite Bezirk",
}


class Dates(unittest.TestCase):
    def check(self, cases):
        for written, spoken in cases.items():
            self.assertEqual(speak_dates(written), spoken)

    def test_dates(self):
        self.check(DATES)

    def test_ordinals(self):
        self.check(ORDINALS)

    def test_roman_numerals(self):
        self.check(ROMANS)

    def test_amounts(self):
        self.check(AMOUNTS)
        for written, spoken in AMOUNTS.items():
            self.assertEqual(speak_amounts(written), spoken)

    def test_austrian_january(self):
        self.assertEqual(speak_dates("Ab 1.1.2025 gilt der neue Tarif."), "Ab ersten Januar zwanzig fünfundzwanzig gilt der neue Tarif.")
        self.assertEqual(speak_dates("Ab 1.1.2025 gilt der neue Tarif.", austrian=True),
                         "Ab ersten Jänner zwanzig fünfundzwanzig gilt der neue Tarif.")
        self.assertEqual(speak_dates("am 7. Jänner und am 2. Feber"), "am siebten Jänner und am zweiten Feber")

    def test_said_twice_is_the_same(self):
        for cases in (DATES, ORDINALS, ROMANS, AMOUNTS):
            for spoken in cases.values():
                self.assertEqual(speak_dates(spoken), spoken)

    def test_normalize(self):
        for written, spoken in SPOKEN.items():
            self.assertEqual(normalize(prepare(written)), spoken)
        self.assertEqual(normalize(prepare("am 1.1.2025", austrian=True)), "am ersten Jänner zwanzig fünfundzwanzig")

    def test_sentences(self):
        self.assertEqual(sentences("Es war kalt. Wir gingen heim! Und dann? Nichts."),
                         ["Es war kalt.", "Wir gingen heim!", "Und dann?", "Nichts."])
        self.assertEqual(sentences("Er kam am 3. dieses Monats. Dann ging er."), ["Er kam am 3. dieses Monats.", "Dann ging er."])
        self.assertEqual(sentences("Er war 12. Dann ging er."), ["Er war 12.", "Dann ging er."])
        self.assertEqual(sentences("Version 1.2. läuft."), ["Version 1.2.", "läuft."])


if __name__ == "__main__":
    unittest.main()
