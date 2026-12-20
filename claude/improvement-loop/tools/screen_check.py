"""Whether the copy's catalogue holds what the story options read for every photo at
dev's places: shot kinds from the ``shot_kind`` label model, and the view embedder's
features. Prints what is lacking and exits 1, or exits 0."""

from __future__ import annotations

import sys
from typing import Any

import numpy as np

from calico.errors import CapabilityError
from calico.models.base import LabelModel

KINDS = "shot_kind"


def photos(n: int) -> str:
    return f"{n} dev photo{'' if n == 1 else 's'}"


def kinds_model(world: Any) -> tuple[Any, list[str]]:
    try:
        model = world.eng.models.get(KINDS)
    except CapabilityError as exc:
        return None, [f"the {KINDS!r} model is unavailable: {exc}"]
    if not isinstance(model, LabelModel):
        return None, [f"the {KINDS!r} model does not predict labels"]
    return model, []


def problems(world: Any) -> list[str]:
    model, found = kinds_model(world)
    name = world.eng.view_feature()
    for place, rows in sorted(world.by_place.items()):
        dev = np.asarray([i for i in rows if world.tier(str(world.cat.keys[i])) == "dev"], int)
        if not len(dev):
            continue
        kept, view = world.features(dev)
        vectors = view.features.get(name) if name else view.embeddings
        if vectors is None:
            found.append(f"{place}: no view features ({name!r}) for its {photos(len(dev))}")
            continue
        norms = np.linalg.norm(np.asarray(vectors, dtype=np.float64), axis=1)
        unusable = len(dev) - len(kept) + int(np.sum(~np.isfinite(norms) | (norms == 0)))
        if unusable:
            found.append(f"{place}: {photos(unusable)} without usable view features")
        if model is not None:
            probs = np.asarray(model.predict_proba(view), dtype=np.float64)
            unkinded = int(np.sum(~np.isfinite(probs).all(axis=1)))
            if unkinded:
                found.append(f"{place}: {photos(unkinded)} without shot kinds")
    return found


def main() -> None:
    import harness

    found = problems(harness.open_world(harness.Grid(whole=True)))
    for line in found:
        sys.stdout.write(f"{line}\n")
    if found:
        raise SystemExit(1)
    sys.stdout.write("pre-check: every dev photo has shot kinds and view features\n")


if __name__ == "__main__":
    main()
