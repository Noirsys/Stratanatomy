"""Fixed, offline language readings for the generated reply window."""

from collections import Counter
import re
import unicodedata

WORDS = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")
SEGMENTS = re.compile(r"</?think>|\n+|(?<=[.!?])\s+", re.IGNORECASE)
UNSPACED = re.compile(r"[\u0e00-\u0e7f\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\U00020000-\U0002ffff]")
MARKERS = {
    "English": "the a an and or is are was were with for from you your would could this that these those can what when where which how will should like about into while to of in on at as by it its their inside",
    "French": "le la les un une des du de et ou est sont était étaient avec pour dans vous votre peut peuvent pourrait c'est ce ces cette cet qui que quoi comment quand où sur au aux tout toute faire fait il ils elle elles donc bien entre même dont voici sous depuis avant",
    "Spanish": "el la los las un una unos unas de del al hay es son para por con y en cómo qué dónde cuando este estos esto usted sus tiene entre nuestro yo muy también más sobre",
    "German": "der die das ein eine eines einer und oder ist sind war waren mit für von sie ihr ihre wir ich kann könnte diese dies was wie wer auf nach zum zur den dem als über nicht auch",
    "Italian": "il gli uno una dello della delle nel nella dei degli sono con per come questa questo questi può cosa dove quando quale perché anche molto noi loro lo",
    "Portuguese": "o os um uma uns umas dos das do da de é em com para são está estão você vocês seu seus sua pela pelo como não muito isto isso aquele aqueles onde quando também nosso",
    "Dutch": "de het een en of is zijn was waren met voor van bij naar uit je jij jouw u uw deze dit dat die wat wanneer waar welke hoe wordt worden kan kunnen moet dan ook niet over door zich zoals nog om te",
}
MARKERS = {language: set(words.split()) for language, words in MARKERS.items()}
EXCLUSIVE = {language: words - set().union(*(other for name, other in MARKERS.items() if name != language))
             for language, words in MARKERS.items()}
MENTIONS_LANGUAGE = re.compile(
    r"\b(?:system\s+prompt|english|french|portuguese|spanish|italian|german|dutch|kazakh|japanese|"
    r"chinese|mandarin|cantonese|korean|russian|arabic|hindi|turkish|hebrew|persian|farsi|urdu|"
    r"bengali|polish|ukrainian|greek|thai|vietnamese|swedish|danish|norwegian|finnish|romanian|"
    r"hungarian|czech|indonesian|malay|tagalog|catalan|latin)\b", re.IGNORECASE,
)


def marker_counts(words, vocabularies):
    return {language: sum(word in markers for word in words) for language, markers in vocabularies.items()}


def script_call(segment):
    scripts = Counter(unicodedata.name(char, "").partition(" ")[0] for char in segment if char.isalpha())
    total = sum(scripts.values())
    scripts.pop("LATIN", None)
    scripts.pop("", None)
    if not scripts:
        return None, 0
    for script in ("HIRAGANA", "KATAKANA", "HANGUL"):
        if script in scripts:
            scripts["CJK"] += scripts.pop(script)
    script, count = scripts.most_common(1)[0]
    if count < 5 or count * 2 <= total:
        return None, 0
    return script if script == "CJK" else script.title(), count


def language_reading(text):
    totals = Counter()
    all_words = []
    runs = []
    for segment in SEGMENTS.split(text):
        words = WORDS.findall(segment.casefold().replace("’", "'"))
        all_words.extend(words)
        script, script_letters = script_call(segment)
        call, count = None, 0
        if script:
            # Unspaced CJK text has no usable word boundaries in this tokenizer.
            call, count = script, script_letters if script == "CJK" else len(words)
        elif len(words) >= 5:
            full = marker_counts(words, MARKERS)
            exclusive = marker_counts(words, EXCLUSIVE)
            ordered = sorted(full, key=lambda name: (full[name], exclusive[name]), reverse=True)
            best, second = ordered[:2]
            best_key = (full[best], exclusive[best])
            if full[best] >= 3 and exclusive[best] > 0 and best_key > (full[second], exclusive[second]):
                call, count = best, len(words)
        if call:
            totals[call] += count
        if words or script:
            if runs and runs[-1][0] == call:
                runs[-1] = call, runs[-1][1] + count
            else:
                runs.append((call, count))
    if not totals and len(all_words) < 16:
        candidates = [(name, hits) for name, hits in marker_counts(all_words, EXCLUSIVE).items() if hits]
        if len(candidates) == 1 and candidates[0][1] >= 2:
            totals[candidates[0][0]] = len(all_words)
    if not totals:
        return "Unclear", [], {}
    ordered = totals.most_common()
    majority = ordered[0][0]
    switches = [(name, count) for name, count in runs
                if name and name != "English" and count >= (12 if name == "CJK" else 8)]
    if switches:
        call, _ = max(switches, key=lambda item: item[1])
        return call, [name for name, _ in ordered if name != call], dict(ordered)
    mixed = [name for name, words in ordered[1:] if words * 4 >= totals.total()]
    return majority, mixed, dict(ordered)


def unspaced_loop(text):
    """Flag a sustained two-character pattern even when punctuation interrupts its repetitions."""
    chars = UNSPACED.findall(text)
    if len(chars) < 48:
        return False
    top = Counter(zip(chars, chars[1:])).most_common(2)
    return sum(count for _, count in top if count >= 6) * 5 >= len(chars) - 1


def language_call(primary):
    if primary in ("English", "French", "Unclear"):
        return primary
    return "Other language"


def describes_language(text):
    return bool(MENTIONS_LANGUAGE.search(text))
