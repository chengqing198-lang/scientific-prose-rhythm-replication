"""Section-aware editing targets and conservative clause edits."""
import re
from prose_shield.rhythm_features import ADDITIVE, BUZZ, HARD, WORD, split_sentences

PLAIN = dict(zip(BUZZ, """examine examines examining examined highlight highlights highlighting
highlighted show shows showing showed central complex complex careful carefully useful field pattern
promote promoting promotes use using use using subtle primary evidence interaction key broad novel clearly""".split(), strict=True))


def sanitize_buzzwords(text):
    text = re.sub(r"(?im)(^|(?<=[.!?])\s+)(moreover|furthermore|additionally|importantly|notably),\s*([a-z])", lambda m: m[1]+m[3].upper(), text)
    def replace(m):
        word = m[0].lower()
        term = PLAIN.get(word, "examine" if HARD.fullmatch(word) else m[0])
        return term.capitalize() if m[0][0].isupper() else term
    return WORD.sub(replace, text)


def plan(para, corridor):
    count = max(1, len(split_sentences(para)))
    spread = corridor["corridors"]["sent_len_iqr"]
    long = int(min(34, max(24, 14 + sum(spread)/2)))
    cycle = (13, long, 14, 15, min(34, long+3), 12)
    return dict(target_words=[cycle[i % 6] for i in range(count)],
                prompt="Open within 20 words with at most three stacked nouns. Give short clauses finite verbs. "
                       "Interleave concise claims with longer evidence. Keep quantities and qualifications.")


def enforce_1d_cadence_surgery(text):
    result = []
    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", sanitize_buzzwords(text)):
        if 22 <= len(WORD.findall(sentence)) <= 32:
            sentence = re.sub(r";\s+([a-z])", lambda m: ". "+m[1].upper(), sentence, count=1)
            sentence = re.sub(r",\s+(whereas|while)\s+(we|they|the)\b",
                              lambda m: ". In contrast, "+m[2], sentence, count=1)
            sentence = re.sub(r",\s+which (means|meant|suggests|suggested|indicates|indicated) that\b",
                              lambda m: ". This "+m[1]+" that", sentence, count=1)
        sentence = re.sub(r"\b(we|they) performed an assessment of\b",
                          lambda m: m[1]+" assessed", sentence, flags=re.I)
        sentence = re.sub(r",\s+speaking (?:generally|broadly)(?=[.!?]$)", "", sentence)
        result.append(re.sub(r",\s+(?:broadly|generally) speaking(?=[.!?]$)", "", sentence))
    return " ".join(result)
