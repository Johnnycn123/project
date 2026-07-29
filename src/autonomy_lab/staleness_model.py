"""STUDY-005's candidate generation: the value of the latest message, judged by its age, on top of the history.

**Target.** As in ``contrast_model``, a forced branch at a recorded decision with legal view x gives the change D in all
groups' costs over the next window when the leader takes the alternative a instead of the cell's base action. Write
delta_a(x) = h_a(x) + m_a(x): h_a is what the legal history alone predicts, m_a what the latest message adds.

**Two stages.**
1. h_a is the shrunk ridge regression of STUDY-004 on the history tokens only, fitted on every record.
2. m_a is fitted to the residuals r = D - h_a(x) on one token per record: ``symbol:none`` when nothing has been
   delivered, otherwise the delivered symbol joined with the class of its age (time since delivery on the leader's
   own clock, edges ``AGE_EDGES_US``). Each cell's weight is sum(r) / (n + penalty): a cell seen n times keeps about
   n / (n + penalty) of its mean residual, and a cell seen fewer than ``min_support`` times gets none, so stale or rare
   messages fall back on the history. An infinite penalty ignores the message altogether.

**Differences from STUDY-004's regression.** The message is valued against a history baseline fitted first, so a
history feature correlated with the symbol cannot borrow its effect; the message enters only through (symbol, age)
cells, so a symbol is worth what it is worth at its age and is never treated as fresh; and ignoring it is an explicit
member of the grid. The deployed rule is a ``linear`` fleet policy: history weights plus message-cell weights.

**Assumptions and cost.** Additivity of the history and message terms, the same assumptions as the regression it builds
on, and no interaction between the message and the history inside a cell (``interaction_failure`` shows the
consequence). Stage 2 is closed form: O(n) per alternative after stage 1.
"""

from __future__ import annotations

from collections.abc import Sequence

from . import contrast_model as cm
from .enumeration import Action
from .fleet import Policy, feature_class
from .numeric import ordered_sum

AGE_EDGES_US = (1100.0, 2000.0, 5000.0, 10_000.0, 20_000.0)


def message_spec(history_spec: dict) -> dict:
    """The history spec with the age of the latest message, read only through its product with the symbol."""
    cuts = tuple(history_spec["history_cuts"]) + (("feedback_age_us", AGE_EDGES_US),)
    return {"history_cuts": cuts, "split": "symbol", "interactions": ("feedback_age_us",)}


def message_token(view) -> str:
    if view.feedback is None:
        return "symbol:none"
    age = view.now_us - view.feedback[2]
    return f"symbol:{view.feedback[0]}&feedback_age_us:{feature_class(age, AGE_EDGES_US)}"


def fit(rows: Sequence[dict], history_spec: dict, alternatives: Sequence[str], history_penalty: float,
        message_penalty: float | None, min_support: int) -> dict:
    """Both stages per alternative; ``message_penalty=None`` ignores the message."""
    base = cm.fit_contrasts(rows, history_spec, alternatives, history_penalty)
    out = {}
    for alternative in alternatives:
        mine = [r for r in rows if r["alternative"] == alternative]
        cells: dict = {}
        for r in mine:
            residual = r["D"] - cm.predict(base[alternative], cm.row_tokens(r["view"], history_spec))
            cells.setdefault(message_token(r["view"]), []).append(residual)
        weights = {}
        support = {token: len(values) for token, values in cells.items()}
        if message_penalty is not None:
            for token, values in sorted(cells.items()):
                if len(values) >= min_support:
                    weights[token] = ordered_sum(sorted(values)) / (len(values) + message_penalty)
        out[alternative] = {"history": base[alternative], "message": weights, "support": support}
    return out


def rule(base_action: str, fits: dict, history_spec: dict, margin: float) -> Policy:
    """The deployed rule: history weights and message-cell weights summed, the lowest estimate below -margin taken."""
    spec = message_spec(history_spec)
    weights = []
    for alternative, f in fits.items():
        table = dict(f["history"]["weights"])
        for token, weight in f["message"].items():
            table[token] = table.get(token, 0.0) + weight
        weights.append((alternative, f["history"]["intercept"], tuple(sorted(table.items()))))
    return Policy("linear", threshold=margin, high=Action(base_action), split=spec["split"],
                  history_cuts=spec["history_cuts"], interactions=spec["interactions"], weights=tuple(weights))


def predict(fits: dict, alternative: str, view, history_spec: dict) -> float:
    f = fits[alternative]
    return cm.predict(f["history"], cm.row_tokens(view, history_spec)) + f["message"].get(message_token(view), 0.0)


def interaction_failure() -> dict:
    """A message whose value flips with the history: an exclusive-or the additive two stages cannot represent.

    Inside the fresh symbol-0 cell the fast path changes the window cost by -1 when the leader's own transaction is
    outstanding and by +1 when it is not; everywhere else the signs are reversed. With both halves equally common,
    neither the history stage nor the message stage sees a main effect, so the rule takes one action in all four
    cases and is wrong in half of them, although a rule reading the product would be right in all four."""
    return {"cell, outstanding": -1.0, "cell, not outstanding": +1.0, "elsewhere, outstanding": +1.0,
            "elsewhere, not outstanding": -1.0}


def describe(fits: dict) -> dict:
    return {alternative: {"intercept": f["history"]["intercept"], "history_tokens": f["history"]["tokens"],
                          "records": f["history"]["records"], "message": f["message"], "support": f["support"]}
            for alternative, f in fits.items()}

