"""Dates, ordinals, Roman numerals and euro amounts as they are said, before the rest of the German front end
(normalize_de.prepare calls speak_dates first, on the raw text):

    3. März 2024, 3.3.2024   -> dritter März zwanzig vierundzwanzig   (after der: dritte; after am, vom, bis, seit: dritten)
    1.1.2025, Austrian       -> erster Jänner zwanzig fünfundzwanzig
    2010 to 2099 as a year   -> zwanzig elf   (not a quantity: "2024 Besucher", "rund 2024", "2024 €")
    der 2. Bezirk            -> der zweite Bezirk; im 19. Jahrhundert -> neunzehnten; 3. Kapitel -> drittes
    Karl VI., Elisabeth II.  -> Karl der sechste, Elisabeth die zweite; unter Karl VI. -> dem sechsten
    Kapitel IV, Band II      -> Kapitel vier, Band zwei
    € 42,50, EUR 42,50       -> 42,50 €   (normalize reads that as "zweiundvierzig Euro fünfzig")
    1.234,50 €, 42,- €       -> 1234,50 €, 42 €
    0,50 €                   -> 50 Cent

sentences() splits a text where the server may pause: not after "3." in "am 3. dieses Monats".
The number words come from num2words; without it only the amounts are rewritten.
"""
import re

try:
    from num2words import num2words as _n2w
except ImportError:
    _n2w = None

L = r"[^\W\d_]"                        # a letter
LU = "[A-ZÀ-ÖØ-Þ]"                     # an upper-case letter (Latin-1: also Ä, Ö, Ü)
LL = "[a-zß-öø-ÿ]"                     # a lower-case letter
D = "[0-9]"

MONTHS = ("Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September", "Oktober", "November", "Dezember")
MONTH = "(?:" + "|".join(MONTHS + ("Jänner", "Feber")) + ")"
START = r"(?:^|[\s(])"


def cardinal(n):
    return _n2w(int(n), lang="de")


def ordinal(n):
    return _n2w(int(n), lang="de", to="ordinal")   # "dritte"


# ------------------------------------------------------------------ amounts
def speak_amounts(text):
    text = re.sub(rf"({D})\s?EUR(?!{L}|{D})", r"\1 €", text)
    text = re.sub(rf"(?<![^\W_])(?:€|EUR)\s?({D}+(?:\.{D}{{3}})*(?:,{D}{{1,2}})?)(?![0-9,.]?{D})", r"\1 €", text)
    euro = rf"\s?(?:€|Euro(?!{L}))"
    text = re.sub(rf"({D}),[-–—]{{1,2}}(?={euro})", r"\1", text)
    text = re.sub(rf"(?<![0-9.,]){D}{{1,3}}(?:\.{D}{{3}})+(?=(?:,{D}{{1,2}})?{euro})", lambda m: m[0].replace(".", ""), text)
    # under one Euro: 0,50 € -> 50 Cent, 0,01 € -> ein Cent
    cent = lambda m: m[0] if int(m[1]) == 0 else "ein Cent" if int(m[1]) == 1 else f"{int(m[1])} Cent"
    return re.sub(rf"(?<![0-9.,])0,({D}{{2}}){euro}", cent, text)


# ------------------------------------------------------------------ Roman numerals (I to XXXIX)
ROMAN = "(?=[IVX])X{0,3}(?:IX|IV|V?I{0,3})"
NUMBERED = re.compile(r"(?:Kapitel|Band|Teil|Anhang|Abschnitt|Artikel|Art|Abs|Phase|Stufe|Akt|Szene|Buch|Klasse|Kategorie|Liga|"
                      r"Quartal|Titel|Tafel|Abbildung|Abb|Tabelle|Folge|Staffel|Runde|Nummer|Nr|Punkt|Weltkrieg|Halle|Block|Zone|"
                      r"Gruppe|Typ|Modell|Variante|Serie|Stadion|Terminal)\Z")
# Vitamin C, Plan B, Generation X: letters, not numbers
LETTERED = re.compile(r"(?:Vitamin|Plan|Generation|Faktor|Hepatitis|Mister|Malcolm|Professor|Dr|Linie|Team|Seite|Tor|Stiege|Tür|Top)\Z")
FUNCTION = re.compile(r"(?:Der|Die|Das|Den|Dem|Des|Im|Am|Zum|Zur|Vom|Beim|Ins|Ein|Eine|Einem|Einen|Einer|In|An|Auf|Und|Oder|Bis|"
                      r"Seit|Nach|Vor|Von|Mit|Für|Unter|Über)\Z")
QUEEN = re.compile(r"(?:Elisabeth|Elizabeth|Maria|Theresia|Katharina|Anna|Viktoria|Victoria|Margarethe|Margrethe|Isabella|Sophie|"
                   r"Zita|Beatrix|Wilhelmina|Juliana|Christina)\Z")
S_NAME = re.compile(r"(?:Franz|Hans|Klaus|Nikolaus|Matthias|Thomas|Andreas|Tobias|Elias|Jonas|Lukas|Markus|Pius|Julius|Augustus|"
                    r"Claudius|Franziskus|Johannes|Paulus|Alois|Louis|Charles|James|Max|Felix|Fritz|Heinz)\Z")


def _governs(prepositions):
    either = "|".join(f"[{w[0].upper()}{w[0]}]{w[1:]}" for w in prepositions.split("|"))
    return re.compile(rf"{START}(?:{either})\s+(?:(?:Kaiser|König|Papst|Kaiserin|Königin|Zar|Herzog|Erzherzog|Fürst|Prinz)\s+)?"
                      rf"(?:{LU}(?:{L}|-)+\s+){{1,3}}\Z")


CASE_DATIVE = _governs("unter|von|vom|mit|bei|nach|zu|seit|vor|neben|aus|zwischen")
CASE_ACCUSATIVE = _governs("für|gegen|durch|ohne|um|bis")
_VALUE = {"I": 1, "V": 5, "X": 10}


def roman(r):
    values = [_VALUE[c] for c in r]
    return sum(-v if v < (values[i + 1] if i + 1 < len(values) else 0) else v for i, v in enumerate(values))


def speak_romans(text):
    def ruler(m):                                        # a name, then the numeral with its dot
        before = m.string[:m.start()]
        name = re.search(rf"{LU}(?:{L}|-)+\Z", before)
        if not name or NUMBERED.match(name[0]) or LETTERED.match(name[0]) or FUNCTION.match(name[0]):
            return m[0]
        name, run = name[0], before + " "                # ... preposition, title, names
        she = bool(QUEEN.match(name))
        genitive = name.endswith("s") and not S_NAME.match(name) and not she
        if genitive:
            article, ending = "des", "n"
        elif CASE_DATIVE.search(run):
            article, ending = ("der" if she else "dem"), "n"
        elif CASE_ACCUSATIVE.search(run):
            article, ending = ("die", "") if she else ("den", "n")
        else:
            article, ending = ("die" if she else "der"), ""
        return f" {article} {ordinal(roman(m[1]))}{ending}{m[2] if m[2] is not None else '.'}"

    text = re.sub(rf" ({ROMAN})\.(?!{L}|{D})(\s+{LL})?", ruler, text)

    def before_noun(m):                                  # an ordinal before a noun (II. Weltkrieg): hand it on as 2.
        word = re.search(rf"(?:{L}|-)+\Z", m.string[:m.start()].rstrip())
        word = word[0] if word else ""
        return m[0] if LETTERED.match(word) or NUMBERED.match(word) else f"{roman(m[1])}."

    text = re.sub(rf"(?<![^\W_]|\.)({ROMAN})\.(?=\s+{L})", before_noun, text)

    def after_noun(m):                                   # a number after Kapitel, Band, Teil ...
        noun = re.search(rf"({LU}{L}+)\.?\Z", m.string[:m.start()])
        return f" {cardinal(roman(m[1]))}" if noun and NUMBERED.match(noun[1]) else m[0]

    return re.sub(rf" ({ROMAN})(?!{L}|{D})", after_noun, text)


# ------------------------------------------------------------------ ordinals
PREP = "in|an|auf|aus|bei|mit|nach|von|zu|seit|vor|hinter|über|unter|neben|zwischen|während|wegen|ab|bis|für|um|durch|gegen|ohne"
ENDING = [(re.compile(pattern, re.I), ending) for pattern, ending in (     # by the words before the number
    (rf"{START}(?:{PREP})\s+(?:der|den|dem|des|einer|einem|einen|eines)\s+\Z", "n"),
    (rf"{START}(?:den|dem|des|im|am|vom|zum|zur|beim|einem|einen|einer|eines|jedem|jeden|diesem|diesen|ihrem|ihren|seinem|"
     r"seinen|meinem|meinen|unserem|unseren)\s+\Z", "n"),
    (rf"{START}(?:der|die|das|ins|ans|aufs|eine|diese|jede|ihre|seine|meine|unsere)\s+\Z", ""),
    (rf"{START}(?:ein|sein|ihr|mein|kein|unser)\s+\Z", "r"),
)]
AGAIN = re.compile(r"(?:^|\s)(?:und|oder|bis|sowie)\s+\Z", re.I)
AFTER_DER = re.compile(rf"{START}der\s+\Z", re.I)
N_FORM = re.compile(rf"{START}(?:den|dem|des|am|vom|zum|beim|bis|ab|seit|vor|nach|von|mit|zu|und|oder)\s+\Z", re.I)
FEMININE = re.compile(r"(?:e|ung|heit|keit|schaft|ion|tät|ik|ur|in|ei)\Z")
NEUTER = re.compile(r"(?:chen|lein|ment|um|tel)\Z|^(?:Jahr|Jahrhundert|Jahrzehnt|Mal|Kind|Haus|Buch|Quartal|Semester|Stockwerk|"
                    r"Obergeschoss|Obergeschoß|Geschoss|Geschoß|Kapitel|Spiel|Tor|Lied|Bild|Zimmer|Gebot|Reich|Programm|Konzert|Stück)\Z")
STARTER = re.compile(r"(?:Dann|Danach|Der|Die|Das|Er|Sie|Es|Wir|Ich|Und|Aber|Doch|Dort|Hier|Im|In|Am|Ein|Eine|Man|Später|Heute|Seit|"
                     r"Nach|Vor|Bei|Mit|Für|Wenn|Als|Da|So|Auch|Nur|Noch|Zum|Zur|Von|Auf|An|Aus|Um|Wer|Was|Wie|Wo|Diese|Dieser|"
                     r"Dieses|Jetzt|Damit|Dabei|Dazu)\Z")


def speak_ordinals(text):
    """der 2. Bezirk -> zweite; im 19. Jahrhundert, in der 2. Reihe -> -n; 2. Bezirk -> zweiter; 2. Reihe -> zweite;
    2. Kapitel -> zweites; am 2. und 3. Tag -> the same ending again. A number that opens a sentence ("1. Kaffee
    bestellen") is a list number and stays."""
    last = ["r"]

    def spoken(m):
        n, following, before = m[1], m[2], m.string[:m.start()]
        if int(n) < 1 or not before.strip() or re.search(r"[.!?…]\s*\Z", before):   # a list number or a new sentence
            return m[0]
        noun = re.match(LU, following) is not None
        ending = next((e for pattern, e in ENDING if pattern.search(before)), None)
        if ending is None and AGAIN.search(before):
            ending = last[0]
        if ending is None:
            if STARTER.match(following):                                           # "Er war 12. Dann ..."
                return m[0]
            ending = ("s" if NEUTER.search(following) else "" if FEMININE.search(following) else "r") if noun else "r"
        elif noun:
            if ending == "r" and NEUTER.search(following):                         # sein 1. Tor -> erstes
                ending = "s"
            if ending == "" and AFTER_DER.search(before) and FEMININE.search(following) and not NEUTER.search(following):
                ending = "n"                                                       # der 4. Runde
        last[0] = ending
        return ordinal(n) + ending

    return re.sub(rf"(?<![^\W_]|[.,])({D}{{1,3}})\.(?=\s+({L}+))", spoken, text)


# ------------------------------------------------------------------ dates
QUANTITY = re.compile(r"(?:rund|etwa|circa|ca\.|über|unter|knapp|fast|mehr als|weniger als|genau)\s+\Z", re.I)


def speak_dates(text, austrian=False):
    """The whole pass: amounts, dates, Roman numerals, ordinals, years. ``austrian``: 1.1. is "Jänner"."""
    text = speak_amounts(text)
    if _n2w is None:
        return text
    year = lambda y: f"zwanzig {cardinal(int(y) % 100)}" if 2010 <= int(y) <= 2099 else y

    def numeric(m):                                      # 3.3.2024, 03.03. -> 3. März 2024
        day, month = int(m[1]), int(m[2])
        if not (1 <= day <= 31 and 1 <= month <= 12):
            return m[0]
        name = "Jänner" if austrian and month == 1 else MONTHS[month - 1]
        return f"{day}. {name}" + (f" {m[3]}" if m[3] else "")

    text = re.sub(rf"(?<![0-9.,])({D}{{1,2}})\.\s?({D}{{1,2}})\.(?:\s?({D}{{4}})(?!{D}))?(?!{D})", numeric, text)

    def named(m):                                        # 3. März 2024
        if not 1 <= int(m[1]) <= 31:
            return m[0]
        before = m.string[:m.start()]
        ending = "" if AFTER_DER.search(before) else "n" if N_FORM.search(before) else "r"
        return f"{ordinal(m[1])}{ending} {m[2]}" + (f" {year(m[3])}" if m[3] else "")

    text = re.sub(rf"(?<![0-9.,])({D}{{1,2}})\. ({MONTH})(?!{L})(?: ({D}{{4}})(?!{D}))?", named, text)
    text = speak_ordinals(speak_romans(text))
    # a year on its own: not a quantity ("2024 Euro", "2024 Besucher", "rund 2024")
    alone = lambda m: m[0] if QUANTITY.search(m.string[:m.start()]) else year(m[1])
    return re.sub(rf"(?<![^\W_]|[.,-])(20[1-9]{D})(?!{D}|[.,]{D}|\s*[€%$]|\s+{LU})", alone, text)


def sentences(text):
    """Split after . ! ? … - but not after a one- or two-digit number with a dot inside a sentence ("am 3. dieses
    Monats": an ordinal that speak_dates left as it was)."""
    out, start = [], 0
    for gap in re.finditer(r"(?<=[.!?…])\s+", text):
        if re.search(rf"(?<![0-9.]){D}{{1,2}}\.\Z", text[:gap.start()]) and re.match(LL, text[gap.end():]):
            continue
        out.append(text[start:gap.start()])
        start = gap.end()
    out.append(text[start:])
    return [s for s in out if s]
