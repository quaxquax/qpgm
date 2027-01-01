import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np

    from qpgm.core.nodes import AmplitudeNode
    from qpgm.core.variables import QVar
    from qpgm.graphs.dag import QuantumBeliefNet
    from qpgm.inference.compiler import QuimbCompiler
    from qpgm.inference.exact import query_posterior

    return AmplitudeNode, QVar, QuantumBeliefNet, mo, np, query_posterior


@app.cell
def _(mo):
    mo.md(r"""
    # Chapter 3 — Coherence, Interference & the Double Slit

    [Chapter 2](02_qbn_compiler.py) ran Monty Hall on the compiler and promised
    that the *same motif* could go quantum. This notebook pays that off — twice
    over, because we also connect back to these Chapter 1 key points:

    - the **invisible phase** from the $\theta$–$\varphi$ sliders finally
      becomes observable, deciding between a bright and a dark fringe;
    - the **structural zeros** of `allow_impossible_parents` appear in the
      wild: the double slit's `Screen` node legitimately carries them.

    **In this chapter you will learn:**
    1. How the Young double slit maps onto a 4-node quantum belief net — and
       why the quantum net needs a `Root` node the classical analog never did
    2. What `coherent_vars` really does to the compiled network, and why the
       default latent trace is *decoherence* in the physical sense
    3. How which-path evidence destroys interference — complementarity, by contraction
    4. What "coherence survives" looks like inside a density matrix
       (off-diagonal entries, computed exactly)
    """)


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

    **Why does a `Root` node exist at all?** In Monty Hall the roots were
    bookkeeping — priors you could hang off any factorization of the joint;
    one of them (`Choice`) was even deterministic. Classically, "left or
    right with probability $\tfrac{1}{2}$ each" needs no hidden common
    cause: a bare two-row table over the slit registers would do.

    Quantumly that table is *wrong physics*. The two paths are not two
    alternatives with probabilities — they are two terms in **one
    amplitude**, $(\|L\rangle + \|R\rangle)/\sqrt{2}$, with a relative
    phase that decides bright versus dark. And in a belief net amplitudes
    only ever flow parent → child: two *parentless* registers can only form
    a product state $\|\psi\rangle_{NL} \otimes \|\psi\rangle_{NR}$, which
    cannot express anti-correlation, let alone a phased one. (Fusing
    $NL, NR$ into a single 4-state variable would bury the phase inside one
    table and leave `Screen` nothing separate to listen to.) The
    superposition must be *born somewhere upstream* and inherited — that is
    `Root`. It is not a prior but the **phase carrier**: the single
    amplitude budget $\sum_{Root} \|\Psi\|^2 = 1$ whose split into two
    paths makes the dark-fringe cancellation exact. Every interference
    effect below is `Root`'s coherence, still alive; every clamp or trace
    between `Root` and the screen kills it. The exercises probe exactly
    this: flip the phase *at the source* (Ex. 2), or forget the source in
    `coherent_vars` (Ex. 3), and the fringe is gone.

    > **Further reading:**
    > - Feynman, Leighton & Sands, *Lectures on Physics*, vol. III, ch. 1 — [online at Caltech](https://www.feynmanlectures.caltech.edu/III_01.html)
    > - Scully & Drühl, *Quantum eraser: A proposed photon correlation experiment concerning observation and "delayed choice"*, [Phys. Rev. A 25, 2208 (1982)](https://doi.org/10.1103/PhysRevA.25.2208)
    """)


@app.cell
def _(mo):
    from pathlib import Path as _Path

    mo.vstack([
        mo.image(
            src=_Path(__file__).parent / "assets" / "still_interference_dots_smear_boxes.jpg",
            width=460,
        ),
        mo.md("The interference pattern building up click by click — each "
              "box marks a dark fringe, our `Screen = 0`. (From the 2016 "
              "quantum-fog meet-up notebook.)"),
    ])


@app.cell
def _(AmplitudeNode, QVar, QuantumBeliefNet, mo, np):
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

        return QuantumBeliefNet([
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
    return build_double_slit, qbn_base


@app.cell
def _(mo):
    import matplotlib.pyplot as _plt

    fig_ds, ax_ds = _plt.subplots(figsize=(4.2, 3.2))
    pos_ds = {"Root": (1.0, 2.0), "NL": (0.0, 1.0), "NR": (2.0, 1.0),
              "Screen": (1.0, 0.0)}
    for v_ds, (px_ds, py_ds) in pos_ds.items():
        ax_ds.add_patch(_plt.Circle((px_ds, py_ds), 0.30, fc="#dbeafe",
                                    ec="black", zorder=2))
        ax_ds.text(px_ds, py_ds, v_ds, ha="center", va="center",
                   fontsize=9, zorder=3)
    for src_ds, dst_ds in [("Root", "NL"), ("Root", "NR"),
                           ("NL", "Screen"), ("NR", "Screen")]:
        ax_ds.annotate("", xy=pos_ds[dst_ds], xytext=pos_ds[src_ds],
                       arrowprops=dict(arrowstyle="-|>", lw=1.5,
                                       shrinkA=22, shrinkB=22))
    ax_ds.set_xlim(-0.7, 2.7)
    ax_ds.set_ylim(-0.7, 2.7)
    ax_ds.set_aspect("equal")
    ax_ds.axis("off")
    fig_ds.tight_layout()

    mo.vstack([
        mo.md("The belief net itself — one root, two anti-correlated slit "
              "registers, and the screen as collider (the Monty Hall motif, "
              "one register deeper):"),
        fig_ds,
    ])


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
    for the interference to survive, `Root` most of all: it is the headwaters
    where the coherence enters. The optional box below makes this
    precise, using the block-matrix isometry picture from Chapter 1.
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ### Why tracing a child decoheres its parent _(Optional — continues Chapter 1's isometry digression)_

    Chapter 1 flattened an `AmplitudeNode` into a block-diagonal isometry
    $M[(x, \Pi');\, \Pi] = \Psi(x \mid \Pi)\,\delta_{\Pi', \Pi}$. That
    picture buys us something concrete here. In the decohered network, the
    parent register carries a density matrix with entries $\rho_{\Pi\Pi'}$
    (ket $\Pi$, bra $\Pi'$). **Tracing the child** — fusing its ket and bra
    wires, i.e. summing the *same* child value $x$ on both sides — multiplies
    each parent entry by

    $$
    D_{\Pi\Pi'} \;=\; \sum_x\, \Psi(x \mid \Pi)\,\Psi^*(x \mid \Pi')
    \;=\; \langle \Psi_{\Pi'} \mid \Psi_\Pi \rangle,
    $$

    the **overlap of the child states conditioned on the two parent values**.
    Now the isometry condition shows its teeth:

    * **Diagonal** ($\Pi = \Pi'$): $D_{\Pi\Pi} = \sum_x |\Psi(x\mid\Pi)|^2 = 1$
      — column normalization *is* trace preservation. Populations are safe.
    * **Off-diagonal**: suppressed by how *distinguishable* the child renders
      the parent's values. For `NL = NOT Root` (a controlled permutation), the
      conditioned columns are orthogonal, $D_{\Pi\Pi'} = \delta_{\Pi\Pi'}$ —
      **total** dephasing. A child that ignored its parent (identical columns)
      would give $D = 1$ — no decoherence at all.

    **Worked out for our net — every entry included.** `NL`'s conditioned
    columns are one-hot and orthogonal:

    $$
    \Psi_{NL}(\cdot \mid Root{=}0) = \begin{pmatrix} 0 \\ 1 \end{pmatrix},
    \qquad
    \Psi_{NL}(\cdot \mid Root{=}1) = \begin{pmatrix} 1 \\ 0 \end{pmatrix}
    \quad\Longrightarrow\quad
    D^{NL} = \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}.
    $$

    `Root` starts pure, $\rho_{Root} = \|+\rangle\langle+\| = \frac{1}{2}
    \begin{pmatrix} 1 & 1 \\ 1 & 1 \end{pmatrix}$, and tracing `NL` acts as
    the entry-wise (Hadamard) product $\rho \circ D$:

    $$
    \rho_{Root} \;\longrightarrow\;
    \frac{1}{2}\begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}
    $$

    — maximally mixed, the coherence simply gone. One fused child wire *is*
    one nonselective measurement of the parent.

    The `Screen`, by contrast, is a *poor* which-path detector for the slit
    registers. Abbreviating the two reachable parent configurations
    $L = (NL, NR) = (1, 0)$ and $R = (0, 1)$, its columns are

    $$
    \Psi_L = \begin{pmatrix} -0.1 \\ 0.010 + 0.995\,i \end{pmatrix},
    \qquad
    \Psi_R = \begin{pmatrix} 0.1\,e^{i\varphi} \\ 0.995 \end{pmatrix},
    $$

    $$
    D^{Screen}_{LR} = \langle \Psi_R \mid \Psi_L \rangle
    = -0.01\,e^{-i\varphi} + 0.995\,(0.010 + 0.995\,i)
    \;\approx\; 0.99\,i \quad (\varphi = 0),
    \qquad \big|D^{Screen}_{LR}\big| \approx 0.99.
    $$

    So *ignoring* the screen leaves 99% of the path coherence in place: the
    joint $(NL, NR)$ state keeps an off-diagonal of magnitude
    $\tfrac{1}{2}|D| \approx 0.495$ instead of the full $\tfrac{1}{2}$.
    $D$ is the detector-quality dial, end to end — exactly $0$ for a perfect
    which-path child (`NL` watching `Root`), exactly $1$ for a child that
    learns nothing, and $0.99$ for our deliberately blurry screen. (The two
    remaining columns never enter: $(0,0)$ is the structural zero and
    $(1,1)$ a dummy — both carry zero population, so their $D$ entries
    multiply zeros.)

    So "the child learns about the parent" and "tracing the child decoheres
    the parent" are literally the same number: $|D_{\Pi\Pi'}|$. That is the
    quantitative form of the which-path tradeoff (Englert's duality relation),
    and it is why the compiler cannot let you trace `NL` while keeping `Root`
    coherent — the fused wire *is* a nonselective measurement of the parent.

    > **Further reading:** B.-G. Englert, *Fringe Visibility and Which-Way
    > Information: An Inequality*, [Phys. Rev. Lett. 77, 2154 (1996)](https://doi.org/10.1103/PhysRevLett.77.2154);
    > Zurek, *Decoherence, einselection, and the quantum origins of the
    > classical*, [arXiv:quant-ph/0105127](https://arxiv.org/abs/quant-ph/0105127)
    """)


@app.cell
def _(mo, np, qbn_base, query_posterior):
    # D matrices straight from the node tables: D[Pi, Pi'] = <col_{Pi'} | col_Pi>
    tab_nl = qbn_base.get_node("NL").data        # (NL, Root)
    D_nl = np.einsum("xp,xq->pq", tab_nl, tab_nl.conj())

    tab_sc = qbn_base.get_node("Screen").data    # (Screen, NL, NR)
    col_L = tab_sc[:, 1, 0]                      # (NL, NR) = (1, 0)
    col_R = tab_sc[:, 0, 1]                      # (NL, NR) = (0, 1)
    D_sc_LR = np.vdot(col_R, col_L)              # <Psi_R | Psi_L>

    # ... and the corresponding density matrices from the engine
    rho_root, _ = query_posterior(qbn_base, ["Root"])
    rho_paths_open, _ = query_posterior(
        qbn_base, ["NL", "NR"], coherent_vars=["Root", "NL", "NR"])

    idx_L, idx_R = 2, 1  # flatten (nl, nr) -> 2*nl + nr: L=(1,0)->2, R=(0,1)->1
    mo.md(rf"""
    **The box's numbers, checked against the engine.** $D$ straight from the
    node tables, $\rho$ from exact contraction:

    ```
    D^NL = {np.round(D_nl, 4)}
    rho_Root (NL traced) = {np.round(np.real(rho_root), 4)}
    ```

    Pure $\|+\rangle\langle+\|$ reduced to $\tfrac{{1}}{{2}} I$ — the
    off-diagonals did not decay, they were *deleted*. And for the screen:

    ```
    D^Screen_LR = {D_sc_LR:.4f}      |D| = {abs(D_sc_LR):.4f}
    rho_(NL,NR) with Screen traced (no evidence):
    {np.round(rho_paths_open, 4)}
    ```

    The path off-diagonal comes out with magnitude
    $\tfrac{{1}}{{2}}|D|$ = {0.5 * abs(D_sc_LR):.4f} (engine:
    {abs(rho_paths_open[idx_L, idx_R]):.4f}) — 99% of the full
    $\tfrac{{1}}{{2}}$, versus *exactly* $\tfrac{{1}}{{2}}$ when we condition
    on the dark spot instead (section 3 below).
    """)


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


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. What "coherence survives" looks like

    The routing flags are not metaphors — they change what the contracted
    **density matrix** contains. Query the slit registers jointly, conditioned
    on a dark-spot detection, with all paths coherent:
    """)


@app.cell
def _(mo, np, qbn_base, query_posterior):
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
        4. **Phases live in the amplitudes**: $|\Psi|^2$ alone (the classical
           view) can never predict a dark fringe.
        """),
        kind="warn",
    )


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


if __name__ == "__main__":
    app.run()
