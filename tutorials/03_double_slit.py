import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np

    from qpgm.core.nodes import AmplitudeNode
    from qpgm.core.variables import QVar
    from qpgm.graphs.dag import QuantumBayesNet
    from qpgm.inference.compiler import QuimbCompiler
    from qpgm.inference.exact import query_posterior

    return AmplitudeNode, QVar, QuantumBayesNet, QuimbCompiler, mo, np, query_posterior


@app.cell
def _(mo):
    mo.md(r"""
    # Chapter 3 — Coherence, Interference & the Double Slit

    [Chapter 2](02_qbn_compiler.py) ran Monty Hall on the compiler and promised
    that the *same motif* could go quantum. This chapter pays that off — twice
    over, because two Chapter 1 loose ends also land here:

    - the **invisible phase** from the $\theta$–$\varphi$ sliders finally
      becomes observable, deciding between a bright and a dark fringe;
    - the **structural zeros** of `allow_impossible_parents` appear in the
      wild: the double slit's `Screen` node legitimately carries them.

    **In this chapter you will learn:**
    1. How the Young double slit maps onto a 4-node quantum belief net
       (the canonical `YoungDoubleSlit.bif` from the quantum-fog lineage)
    2. What `coherent_vars` really does to the compiled network, and why the
       default latent trace is *decoherence* in the physical sense
    3. How which-path evidence destroys interference — complementarity, by contraction
    4. What "coherence survives" looks like inside a density matrix
       (off-diagonal entries, computed exactly)
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. The physics, and the map to a belief net

    Feynman called the double slit the only mystery of quantum mechanics:
    particles arrive at the screen in lumps like bullets, yet the pattern
    they build is the interference pattern of waves — and any attempt to
    learn *which slit* each particle took destroys that pattern.

    Our network (same collider motif as Monty Hall):

    | node | role | Monty Hall analog |
    |---|---|---|
    | `Root` | source emits a superposition $(\|0\rangle + \|1\rangle)/\sqrt{2}$ | `Prize` prior |
    | `NL`, `NR` | which-slit registers, **anti-correlated by construction**: `NL = NOT Root`, `NR = Root` | intermediate doors |
    | `Screen` | detector: spot 0 (dark) or 1 (bright), amplitudes conditioned on the slit | `Monty` (the collider) |

    The screen amplitudes come from the classic `YoungDoubleSlit.bif`:
    via the left slit the dark-spot amplitude is $-0.1$; via the right slit
    it is $+0.1$. Equal magnitudes, **opposite signs** — the setup for
    destructive interference.

    > **Further reading:**
    > - Feynman, Leighton & Sands, *Lectures on Physics*, vol. III, ch. 1 — [online at Caltech](https://www.feynmanlectures.caltech.edu/III_01.html)
    > - Scully & Drühl, *Quantum eraser: A proposed photon correlation experiment concerning observation and "delayed choice"*, [Phys. Rev. A 25, 2208 (1982)](https://doi.org/10.1103/PhysRevA.25.2208)
    """)
    return


@app.cell
def _(AmplitudeNode, QVar, QuantumBayesNet, mo, np):
    def build_double_slit(phi=0.0):
        """The YoungDoubleSlit belief net; `phi` adds a controllable phase to
        the right-slit dark-spot amplitude (used by the fringe slider below)."""
        root = QVar("Root", dim=2)
        nl = QVar("NL", dim=2)
        nr = QVar("NR", dim=2)
        screen = QVar("Screen", dim=2)
        s = 1.0 / np.sqrt(2.0)

        amp_screen = np.zeros((2, 2, 2), dtype=np.complex128)
        amp_screen[0, 1, 0] = -0.1                                   # via left slit -> dark
        amp_screen[1, 1, 0] = 0.0100546310011561 + 0.9949366333568337j  # via left -> bright
        amp_screen[0, 0, 1] = 0.1 * np.exp(1j * phi)                 # via right slit -> dark
        amp_screen[1, 0, 1] = 0.99498743710661995                    # via right -> bright
        amp_screen[1, 1, 1] = 1.0  # dummy column: (1,1) unreachable
        # column (0,0) stays ALL ZEROS: a structural zero (Chapter 1!)

        return QuantumBayesNet([
            AmplitudeNode("Root", child=root, parents=[],
                          amplitudes=np.array([s, s], dtype=np.complex128)),
            AmplitudeNode("NL", child=nl, parents=[root],
                          amplitudes=np.array([[0.0, 1.0], [1.0, 0.0]])),
            AmplitudeNode("NR", child=nr, parents=[root],
                          amplitudes=np.array([[1.0, 0.0], [0.0, 1.0]])),
            AmplitudeNode("Screen", child=screen, parents=[nl, nr],
                          amplitudes=amp_screen, allow_impossible_parents=True),
        ])

    import warnings as _warnings
    with _warnings.catch_warnings(record=True) as zero_col_warning:
        _warnings.simplefilter("always")
        qbn_base = build_double_slit()

    mo.md(f"""
    The net is built. Note the warning qpgm raised — this is Chapter 1's
    structural-zero mechanism in the wild:

    ```
    {zero_col_warning[0].message}
    ```

    `NL = NOT Root` and `NR = Root` force the slit registers anti-correlated:
    only $(NL, NR) = (1, 0)$ or $(0, 1)$ can occur. The $(0,0)$ column is
    left as zeros — the honest assertion "this configuration cannot occur" —
    and the $(1,1)$ column is a never-reached dummy. Querying either yields
    exactly probability 0, never fabricated physics.
    """)
    return build_double_slit, qbn_base, zero_col_warning


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. The three ways to ask

    Recall Chapter 2's routing table. For the double slit, the slit registers
    are the interesting latents, and the compiler offers three natural
    questions:

    1. **Fully coherent** (`coherent_vars=["Root", "NL", "NR"]`): every
       ket/bra wire pair stays *split* and is summed independently — the two
       paths' amplitudes add before squaring. This is the quantum experiment.
    2. **Default latent trace**: each latent's wires are *fused* — the network
       carries only the diagonal $\rho_{xx}$, i.e. "the environment learned
       the path". This is decoherence, literally: the amplitudes square
       *before* adding.
    3. **Which-path evidence** (clamp `Root`): we look. Interference must die
       on the spot — complementarity is not negotiable.

    One subtlety: coherence is contagious *downstream*. Because `NL` and `NR`
    are isometric children of `Root`, tracing any one of them forces
    ket = bra on its parent too — so **all three** must be declared coherent
    for the interference to survive.
    """)
    return


@app.cell
def _(mo, np, qbn_base, query_posterior):
    ket_0 = np.array([1.0, 0.0], dtype=np.complex128)

    rho_coherent, _ = query_posterior(
        qbn_base, ["Screen"], coherent_vars=["Root", "NL", "NR"])
    rho_traced, _ = query_posterior(qbn_base, ["Screen"])
    rho_whichpath, _ = query_posterior(
        qbn_base, ["Screen"], evidence={"Root": ket_0})

    p_coh = np.real(np.diag(rho_coherent))
    p_tr = np.real(np.diag(rho_traced))
    p_wp = np.real(np.diag(rho_whichpath))
    mo.md(f"""
    | question | $P(\\text{{dark}})$ | $P(\\text{{bright}})$ |
    |---|---|---|
    | coherent paths | **{p_coh[0]:.4f}** | {p_coh[1]:.4f} |
    | latent trace (default) | {p_tr[0]:.2f} | {p_tr[1]:.2f} |
    | which-path evidence | {p_wp[0]:.2f} | {p_wp[1]:.2f} |

    Same network, same tables — three different physics. Coherent: the dark
    spot's amplitudes $s(-0.1) + s(+0.1)$ cancel **exactly**. Traced or
    watched: probabilities $0.5(0.01) + 0.5(0.01) = 0.01$ add instead.
    Interference is worth exactly two orders of magnitude here.
    """)
    return ket_0, p_coh, p_tr, p_wp, rho_coherent, rho_traced, rho_whichpath


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. What "coherence survives" looks like

    The routing flags are not metaphors — they change what the contracted
    **density matrix** contains. Query the slit registers jointly, conditioned
    on a dark-spot detection, with all paths coherent:
    """)
    return


@app.cell
def _(ket_0, mo, np, qbn_base, query_posterior):
    spot_dark = np.array([1.0, 0.0], dtype=np.complex128)  # Screen = 0
    rho_paths, _ = query_posterior(
        qbn_base, ["NL", "NR"], evidence={"Screen": spot_dark},
        coherent_vars=["Root", "NL", "NR"])

    mo.md(f"""
    The joint state of $(NL, NR)$ given a dark-spot click:

    ```
    {np.round(rho_paths, 4)}
    ```

    Diagonals $1/2, 1/2$ over $|01\\rangle, |10\\rangle$ — but the
    **off-diagonals are $-1/2$**, not zero: the state is the coherent
    superposition $(|01\\rangle - |10\\rangle)/\\sqrt{{2}}$, not a classical
    coin flip. Had we traced the paths, those off-diagonals would be exactly
    zero — same diagonals, different physics. The density matrix is where
    "decoherence" stops being a slogan.
    """)
    return rho_paths, spot_dark


@app.cell
def _(mo):
    mo.md(r"""
    ### Try it: dial the phase, watch the fringe

    Chapter 1's slider showed a phase that *nothing* could see. Here is the
    promised payoff: we add a phase $\varphi$ to the right slit's dark-spot
    amplitude, $+0.1 \to 0.1\,e^{i\varphi}$. The cancellation becomes
    $\propto |{-1} + e^{i\varphi}|^2$ — slide from $\varphi = 0$ to
    $\pi$ and the dark fringe fills in. (The curve is computed from the
    network itself, one contraction per point.)
    """)
    return


@app.cell
def _(mo):
    phi_slider = mo.ui.slider(
        start=0, stop=360, step=5, value=0,
        label="φ (right-slit phase, degrees)", show_value=True,
    )
    phi_slider
    return (phi_slider,)


@app.cell
def _(build_double_slit, mo, np, phi_slider, query_posterior):
    import matplotlib.pyplot as plt

    phis = np.linspace(0, 2 * np.pi, 25)
    fringe = []
    for ph in phis:
        rho_ph, _ = query_posterior(
            build_double_slit(ph), ["Screen"],
            coherent_vars=["Root", "NL", "NR"])
        fringe.append(np.real(np.diag(rho_ph))[0])

    rho_now, _ = query_posterior(
        build_double_slit(np.deg2rad(phi_slider.value)), ["Screen"],
        coherent_vars=["Root", "NL", "NR"])
    p_now = np.real(np.diag(rho_now))[0]

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(np.rad2deg(phis), fringe, color="steelblue")
    ax.plot([phi_slider.value], [p_now], "o", color="crimson", markersize=10)
    ax.set_xlabel("phase φ (degrees)")
    ax.set_ylabel("P(dark spot)")
    ax.set_ylim(bottom=0)
    fig.tight_layout()

    mo.vstack([
        mo.md(f"$\\varphi = {phi_slider.value}^\\circ$ → $P(\\text{{dark}}) = {p_now:.4f}$"),
        fig,
    ])
    return fig, fringe, p_now, phis, plt, rho_now


@app.cell
def _(mo):
    mo.callout(
        mo.md(r"""
        **Chapter 3 pitfall card**

        1. **Coherence is all-or-nothing downstream**: tracing an isometric
           child forces its parent to decohere. Declare *every* var on the
           coherent path (`Root`, `NL`, `NR` here), or the interference
           quietly dies.
        2. **Default = classical**: forget `coherent_vars` and you silently
           get the decohered answer — numerically plausible, physically wrong.
        3. **Zero columns are load-bearing**: removing
           `allow_impossible_parents=True` here is an error, and padding the
           column would fabricate amplitude on an impossible configuration.
        4. **Phases live in the amplitudes**: $|A|^2$ alone (the classical
           view) can never predict a dark fringe.
        """),
        kind="warn",
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Exercises

    1. **Partial which-path.** Clamp `Root` with the vector
       $[\sqrt{0.9}, \sqrt{0.1}]$ (a noisy path detector that is only 90%
       reliable). Compute $P(\text{dark})$ — can you interpret it as
       $0.9 \times$ (decohered) $+\ 0.1 \times$ (coherent)? Where does that
       mixture rule come from?
    2. **Half-silvered mirror.** Replace the Root amplitudes $[s, s]$ with
       $[s, -s]$. Predict the new screen distribution before running it —
       what changes, and why does a sign flip at the *source* matter at all?
    3. **Find the contamination.** Build the net, then query with
       `coherent_vars=["NL", "NR"]` only (forgetting `Root`). What
       $P(\text{dark})$ do you get, and which wire fusion caused it?
       (Answer key: `tests/test_compiler.py` double-slit tests.)

    ---

    **Next:** [Chapter 4 — quantum Markov chains & QHMMs](04_quantum_markov.py):
    time, noise, and the Kraus operators from Chapter 1 chained into dynamics.

    **References**
    - Feynman, Leighton & Sands, vol. III, [ch. 1](https://www.feynmanlectures.caltech.edu/III_01.html)
    - Scully & Drühl, *Quantum eraser*, [Phys. Rev. A 25, 2208 (1982)](https://doi.org/10.1103/PhysRevA.25.2208)
    - R. Tucci, *A Quantum Bayesian Net*, [arXiv:quant-ph/9706039](https://arxiv.org/abs/quant-ph/9706039)
    - qpgm spec: `architecture.md` §5–6, §9 (double-slit acceptance tests); `tests/test_compiler.py`, `tests/test_exact.py`
    """)
    return


if __name__ == "__main__":
    app.run()
