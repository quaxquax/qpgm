"""A local mock of the Rhyme (RhymeQ) beta SDK, implementing the documented
branch-amplitude semantics of the real simulator
(`qb-rhyme/rhyme-beta-main/dist-0.1.0b1/rhyme.pyi` and the language
reference, sections 3 and 6).

Why this exists: the shipped beta binary is Linux/x86-64 only, so the real
`rhyme` module cannot be imported on macOS. Tests inject this mock into
`sys.modules["rhyme"]` as a fallback. Everything here follows the public
documentation: quantum objects hold superpositions over basis values;
objects are joined (tensor product) on first joint use; `combine` mixes
paired amplitudes with a unitary 2x2; `add_phase` rotates per-branch phases;
`measure`/`observe` collapse and renormalize.

Only the subset of the API used by `qpgm.inference.rhyme_compiler` is
implemented: `quint`, `combine`, `add_phase`, `measure`, `observe`.
"""

import cmath
import itertools

import numpy as np

_rng = np.random.default_rng()


def seed(s: int) -> None:
    """Reseed the mock's sampling RNG (test reproducibility)."""
    global _rng
    _rng = np.random.default_rng(s)


class _Group:
    """A set of quantum objects the simulator treats jointly."""

    __slots__ = ("members", "amps")

    def __init__(self, members, amps):
        self.members = list(members)
        self.amps = dict(amps)  # tuple of basis values -> complex amplitude


class qobject:
    """Minimal stand-in for rhyme.qobject (see language reference 3.1)."""

    def __init__(self, *values, name: str = ""):
        self.name = name
        if not values:
            values = (self.zero_value(),)
        n = len(values)
        self._group = _Group([self], {(v,): 1.0 / np.sqrt(n) for v in values})

    def zero_value(self):
        return None

    def observe(self):
        return observe(self)


class quint(qobject):
    """Unsigned quantum integer; `size` is only a width assertion (ignored)."""

    def __init__(self, *u: int, size: int = 0, name: str = ""):
        super().__init__(*u, name=name)

    def zero_value(self) -> int:
        return 0


def _merge(q) -> _Group:
    """Join the groups of the given objects (tensor product), per reference
    6.1: objects are automatically joined when an operation involves more
    than one of them."""
    groups = []
    for obj in q:
        if all(obj._group is not g for g in groups):
            groups.append(obj._group)
    if len(groups) == 1:
        return groups[0]
    members = [o for g in groups for o in g.members]
    amps = {}
    for combo in itertools.product(*(g.amps.items() for g in groups)):
        t = tuple(v for items, _ in combo for v in items)
        a = 1.0 + 0.0j
        for _, amp in combo:
            a *= amp
        amps[t] = a
    merged = _Group(members, amps)
    for o in members:
        o._group = merged
    return merged


def combine(u11, u12, u21, u22, pair, lr, *q) -> None:
    """General mixing of paired amplitudes (reference 6.8).

    Left/right amplitudes a, b become u11*a + u12*b and u21*a + u22*b.
    `pair` receives one basis value per object in `q` and returns their
    paired values; other joint components are left unchanged (natural
    extension). Self-paired branches are unaffected.
    """
    g = _merge(q)
    idx = [g.members.index(o) for o in q]
    new_amps = {}
    done = set()
    for t, a in list(g.amps.items()):
        if t in done:
            continue
        qvals = tuple(t[i] for i in idx)
        pvals = pair(*qvals)
        if len(q) == 1 and not isinstance(pvals, tuple):
            pvals = (pvals,)  # single object: pair returns a bare value
        t2 = list(t)
        for i, v in zip(idx, pvals):
            t2[i] = v
        t2 = tuple(t2)
        if t2 == t:
            new_amps[t] = new_amps.get(t, 0.0) + a
            done.add(t)
            continue
        b = g.amps.get(t2, 0.0 + 0.0j)
        if lr(*qvals):
            lt, rt, la, ra = t, t2, a, b
        else:
            lt, rt, la, ra = t2, t, b, a
        new_amps[lt] = u11 * la + u12 * ra
        new_amps[rt] = u21 * la + u22 * ra
        done.add(t)
        done.add(t2)
    g.amps = {t: a for t, a in new_amps.items() if abs(a) > 1e-15}


def add_phase(rot_angle, *q) -> None:
    """Rotate each joint basis value's amplitude by rot_angle() (6.4)."""
    g = _merge(q)
    idx = [g.members.index(o) for o in q]
    for t in list(g.amps):
        g.amps[t] *= cmath.exp(1j * rot_angle(*(t[i] for i in idx)))


def measure(label, *q, destructive: bool = False):
    """Observe a label; collapse to branches carrying the sampled label and
    renormalize (6.3). Outcome probabilities are summed |amp|^2 per label."""
    g = _merge(q)
    idx = [g.members.index(o) for o in q]
    buckets = {}
    for t in g.amps:
        lab = label(*(t[i] for i in idx))
        buckets.setdefault(lab, []).append(t)
    labels = list(buckets)
    weights = np.array(
        [sum(abs(g.amps[t]) ** 2 for t in buckets[lab]) for lab in labels])
    probs = weights / weights.sum()
    chosen = labels[_rng.choice(len(labels), p=probs)]
    keep = set(buckets[chosen])
    norm = np.sqrt(sum(abs(g.amps[t]) ** 2 for t in keep))
    g.amps = {t: a / norm for t, a in g.amps.items() if t in keep}
    if destructive:
        raise NotImplementedError("mock only supports destructive=False")
    return chosen


def observe(*q):
    """Collapse the given objects (6.2). Scalar for one object, else tuple."""
    if len(q) == 1:
        return measure(lambda v: v, q[0])
    return measure(lambda *vs: tuple(vs), *q)
