"""Last safeguard for exact ASR text competing with everyday near-homophones."""

from .race_ear import evidence, intent


def verify(model, text, logp):
    label = intent(text)
    if label < 0:
        proposal = model.suggest(text, logp)
        if proposal is not None:
            return proposal["class"]
    elif label >= 4:
        # A raw string can match a motor command even if 'свет' or
        # 'чередой' has similar acoustic support. Ask when in doubt.
        e = evidence(text, logp)
        if e is None or e[0] != label or e[2][14] < 2.2 or e[2][1] < 2.2:
            return 9
    return None
