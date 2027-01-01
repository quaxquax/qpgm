import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
async def _():
    import importlib
    import sys
    import types
    import marimo as mo
    import numpy as np

    if sys.platform == "emscripten":
        # 1. Mock C-extension packages that cannot run in WebAssembly
        _identity_dec = lambda *a, **kw: (
            a[0] if a and callable(a[0]) else (lambda f: f)
        )
        fake_numba = types.ModuleType("numba")
        fake_numba.njit = _identity_dec
        fake_numba.jit = _identity_dec
        fake_numba.vectorize = _identity_dec
        fake_numba.guvectorize = _identity_dec
        fake_numba.prange = range
        sys.modules["numba"] = fake_numba

        fake_psutil = types.ModuleType("psutil")
        fake_psutil.cpu_count = lambda logical=True: 1
        fake_psutil.virtual_memory = lambda: types.SimpleNamespace(
            total=4 * 1024**3, available=2 * 1024**3
        )
        sys.modules["psutil"] = fake_psutil
 
        # 2. Install Pyodide-compatible dependencies and your bundled wheel with deps=False
        import micropip

        await micropip.install(
            ["numpy", "scipy", "autoray", "opt_einsum", "cytoolz", "tqdm", "cotengra"]
        )
        await micropip.install("quimb", deps=False)
        wheel_url = str(
            mo.notebook_location() / "public" / "wheels" / "qpgm-0.1.0-py3-none-any.whl"
        )
        await micropip.install(wheel_url, deps=False)

    # 3. Import dynamically so marimo's static scanner skips auto-installing qpgm at boot
    _nodes = importlib.import_module("qpgm.core.nodes")
    AmplitudeNode = _nodes.AmplitudeNode
    QuantumMarkovNode = _nodes.QuantumMarkovNode

    _validation = importlib.import_module("qpgm.core.validation")
    check_cptp = _validation.check_cptp
    check_isometry = _validation.check_isometry

    _variables = importlib.import_module("qpgm.core.variables")
    QVar = _variables.QVar
    return AmplitudeNode, QVar, QuantumMarkovNode, mo, np


@app.cell
def _(mo):
    mo.md(r"""
    # Chapter 1 — Core Data Structures: `QVar`, `AmplitudeNode`, `QuantumMarkovNode`

    **Quantum mechanics and probability theory are not unrelated mathematical disciplines. qpgm explores their common structure through graphical models.**

    *Some historical background*:
    > **A century of probability in quantum mechanics.** In 1926, months after
    > writing down his time-dependent wave equation, and after Born established
    > that the square of the wavefunction can be interpreted as a probability distribution,
    > Schrödinger showed that his wave equation could be recast as a **continuity equation**,
    > $\partial_t \rho + \nabla \cdot \mathbf{j} = 0$, describing how the
    > probability density $\rho = |\psi|^2$ flows through space like a conserved
    > fluid — never created or destroyed, only transported. Quantum mechanics
    > was thus a theory of *evolving probabilities* from its very infancy. Over
    > the intervening century, the graphical methods of stochastics — Markov
    > chains, hidden Markov models, belief networks — were progressively
    > carried into quantum theory. Most radically, Jacob
    > Barandes' recent [stochastic–quantum correspondence](https://arxiv.org/abs/2302.10786)
    > argues the relationship is deeper than analogy: unitary quantum mechanics
    > *is* an indivisible stochastic process in disguise. `qpgm` is a
    > computational home for that viewpoint — and this series teaches you to
    > build with it.

    Welcome to the **qpgm tutorial series**. qpgm (*Quantum Probabilistic Graphical
    Models*) compiles quantum belief networks — the quantum generalization of what
    statisticians call *Bayesian* networks — and quantum Markov chains into
    [quimb](https://quimb.readthedocs.io) tensor networks for exact, approximate,
    and differentiable inference. We say **belief network** throughout: the graphs
    encode what the model *believes* about the world, and [Bayes' rule for conditional
    probabilities](https://en.wikipedia.org/wiki/Bayes'_theorem) is just one of the
    tools used to query them.

    **This chapter** covers the three building blocks every model is made of.
    Everything here is small enough to check by hand — that's the point. Later
    chapters assemble these pieces into graphs and run inference on them.

    ***Prerequisites:*** *undergrad quantum mechanics (states, Born rule, unitary
    evolution), fundamentals of stochastics and intermediate Python (NumPy arrays, slicing).*

    You can run this documentation in browser with the WebAssembly edition, or download the
    [qpgm repo](https://github.com/quaxquax/qpgm/) and start the tutorial with:

    ```bash
    marimo edit tutorials/01_core_nodes.py
    ```

    **In this chapter you will learn:**
    1. How qpgm labels quantum registers (`QVar`)
    2. Why a quantum belief network node is a *family of normalized columns*
       (`AmplitudeNode`)
    3. A shortcut to superposition
    4. How classical probability tables embed as amplitude tables (`from_probabilities`)
    5. How noisy quantum dynamics are described by [Kraus operators](https://en.wikipedia.org/wiki/Quantum_operation)
       (`QuantumMarkovNode`) — including qpgm's **transpose layout convention**,
       the single most common source of bugs
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Variables: `QVar`

    A `QVar` is just a **named register with a dimension** — the quantum analog
    of a random variable in a classical belief network. A qubit is `dim=2`,
    a qutrit `dim=3`, and a classical variable with $k$ states can be represented
    by a `dim=k` register. In that case, its physical interpretation is restricted to
    diagonal (incoherent) structure (in the chosen configuration basis).


    `QVar`s are immutable and hashable, so graphs can use them as dictionary keys.

    Code example:

    ```python
    qubit = QVar("X", dim=2)
    prize_door = QVar("P", dim=3)  # classical variable: 3 doors

    # Immutability is enforced: uncommenting the next line raises AttributeError
    # qubit.dim = 4


    ```
    """)


@app.cell
def _(QVar, mo):
    qubit = QVar("X", dim=2)
    prize_door = QVar("P", dim=3)  # classical variable: 3 doors

    # Immutability is enforced: uncommenting the next line raises AttributeError
    # qubit.dim = 4

    mo.md(f"""
    - `{qubit}` — a qubit register
    - `{prize_door}` — a 3-state classical register

    Trying `QVar("bad", dim=0)` raises `ValueError: dimension must be >= 1`.
    """)


@app.cell
def _(mo):
    import matplotlib.pyplot as _plt

    fig_h, ax_h = _plt.subplots(figsize=(2.0, 2.6))
    pos_h = {"P_in": (0.0, 1.0), "X_out": (0.0, 0.0)}
    for v_h, (px_h, py_h) in pos_h.items():
        ax_h.add_patch(_plt.Circle((px_h, py_h), 0.26, fc="#dbeafe",
                                   ec="black", zorder=2))
        ax_h.text(px_h, py_h, v_h, ha="center", va="center",
                  fontsize=9, zorder=3)
    ax_h.annotate("", xy=pos_h["X_out"], xytext=pos_h["P_in"],
                  arrowprops=dict(arrowstyle="-|>", lw=1.5,
                                  shrinkA=20, shrinkB=20))
    ax_h.set_xlim(-0.7, 0.7)
    ax_h.set_ylim(-0.7, 1.7)
    ax_h.set_aspect("equal")
    ax_h.axis("off")
    fig_h.tight_layout()

    mo.vstack([
        mo.md("## 2. `AmplitudeNode`: quantum CPTs are isometries"),
        mo.md("As a graph: the smallest non-trivial belief net — one parent, "
              "one child, one conditional proabilities table (CPT) on the arrow:"),
        fig_h,
    ])


@app.cell
def _(mo):
    mo.md(r"""
    In a **classical** belief network, a node stores a conditional probability
    table $P(x \mid \text{parents})$ — one normalized *probability* distribution
    per parent configuration. This conditioning on the parent configuration carries
    over directly to the quantum generalization. In mathematical lingo, we can call it an
    isometric extension.

    The key difference is that in a **quantum** belief network (Tucci, 1995),
    a node instead stores **probability amplitudes** $\Psi(x \mid \text{parents})$:
    a complex tensor whose index order is `(child, parent_1, parent_2, ...)`.
    For each fixed parent configuration, the child column must be a valid
    (normalized) state vector:

    $$
    \sum_x |\Psi(x \mid \Pi)|^2 = 1 \quad \text{for every parent config } \Pi
    $$

    i.e. the table is an **isometry** from the parent Hilbert space into the
    child⊗parent space. This is exactly what unitary evolution + the Born rule
    demand — and it's what qpgm validates on construction. The next paragraph
    explains in more detail what this isometry means, and what it buys us, but it's
    not required reading. You can use this software without diving deeper into
    these mathematical underpinnings.

    > **Further reading:**
    > - R. Tucci, *A Quantum Bayesian Net* — [arXiv:quant-ph/9706039](https://arxiv.org/abs/quant-ph/9706039)
    > - Nielsen & Chuang, *Quantum Computation and Quantum Information*, §2.2 (Born rule) & §4.2 (unitary gates)

    The following code creates the simplest 2 node quantum belief network for creating a basic superposition with an amplitude node that is equivalent to a Hadamard transform.
    ```python
    p_in, x_out = QVar("P_in", dim=2), QVar("X_out", dim=2)
    H = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2)

    hadamard_node = AmplitudeNode(
        name="H", child=x_out, parents=[p_in], amplitudes=H
    )
    ```
    """)


@app.cell
def _(AmplitudeNode, QVar, mo, np):
    # A node WITH parents: one state vector per parent configuration.
    # "Apply H to the parent" — each column is H|p>:
    p_in, x_out = QVar("P_in", dim=2), QVar("X_out", dim=2)
    H = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2)

    hadamard_node = AmplitudeNode(
        name="H", child=x_out, parents=[p_in], amplitudes=H
    )

    mo.md(f"""
    The table has shape `(child, parent) = {hadamard_node.data.shape}`:

    ```
    {hadamard_node.data}
    ```

    Column 0 is $H|0\\rangle = |+\\rangle$, column 1 is $H|1\\rangle = |-\\rangle$.
    Each column is individually normalized — that is the isometry condition.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Why "isometry", exactly? _(Optional reading for the mathematically inclined)_

    We can flatten *every* node's conditional table into a matrix this way:
    with a single parent the table already **is** a matrix, and with several
    parents their indices simply merge into one compound index $\Pi$. The
    real move is the next step — embedding that matrix with a diagonal
    block structure, rows indexed by (child, parent), columns by
    parent alone:

    $$
    M[(x, \Pi');\, \Pi] \;=\; \Psi(x \mid \Pi)\,\delta_{\Pi', \Pi}
    $$

    Now compute $M^\dagger M$. The Kronecker delta forces different parent
    configurations onto *orthogonal rows*, so all column cross-terms vanish
    automatically, and each diagonal entry is exactly the column norm
    $\sum_x |\Psi(x \mid \Pi)|^2 = 1$ we demanded above. Hence

    $$
    M^\dagger M = I \quad\text{on the parent space}
    $$

    — and a rectangular matrix with orthonormal columns **is**, by
    definition, an isometry: an inner-product-preserving map into the larger
    child⊗parent space. (Not a unitary: a unitary must be square, and here
    the output space is strictly bigger than the input space.)

    Worth a mental note: had we *only* flattened, skipping the diagonal
    embedding, the off-diagonal entries of $M^\dagger M$ would survive as
    the column overlaps $\sum_x \Psi^*(x \mid \Pi)\,\Psi(x \mid \Pi')$ —
    exactly the **decoherence factor** we will compute in Chapter 3 when a
    child gets traced out. The $\delta$ blocks are what collapse that
    overlap matrix to the identity.

    This framing earns its keep twice over. First, it explains why
    **per-column normalization is the entire validation**: orthogonality
    between distinct parent columns comes free from the block structure, so
    "every column is a unit vector" *is* the full condition — nothing else
    needs checking. Second, it explains the physics. The node models a
    *controlled* preparation: the parent register acts as a control and
    remains unchanged, while an initially prepared child register is
    transformed into a state determined by the parent configuration (e.g.
    the control line of a CNOT survives the gate). Each parent basis state
    $|\Pi\rangle$ evolves to a normalized state $U|\Pi\rangle$ in the joint
    space — the table is just that map written out column by column. Conversely,
    related to this, [Stinespring dilation](https://en.wikipedia.org/wiki/Stinespring_dilation_theorem)
    guarantees every isometry can be completed to a unitary on a larger
    space, so "isometric node" is *equivalent* to "embeddable in ordinary
    unitary quantum mechanics". And once every node is an isometry,
    probability flows through the network as a strictly conserved quantity —
    the discrete, graphical descendant of Schrödinger's continuity equation
    from the introduction.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. A shortcut to quantum state preparation.

    Classical probabilities don't know about quantum superpositions and the latter is a defining feature of quantum states. To introduce them from the outset to our graphical probability models we can use a parentless root node for quantum state preparation.

    Here's a code example for the |+> state (equal superposition of |0> and |1>) followed by the calculation of the associated Born probabilities.

    ```python
    x = QVar("X", dim=2)
    plus_state = AmplitudeNode(
        name="plus",
        child=x,
        parents=[],
        amplitudes=np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2),
    )

    born_probs = np.abs(plus_state.data) ** 2
    ```
    """)


@app.cell
def _(AmplitudeNode, QVar, mo, np):
    # A root node (no parents) is a state-preparation node: a single column.
    # The |+> state: equal superposition of |0> and |1>.
    x = QVar("X", dim=2)
    plus_state = AmplitudeNode(
        name="plus",
        child=x,
        parents=[],
        amplitudes=np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2),
    )

    born_probs = np.abs(plus_state.data) ** 2
    mo.md(f"""
    Amplitudes: `{plus_state.data}`

    Born probabilities $|\\Psi|^2$: `{born_probs}` — column norm `{np.sum(born_probs):.6f}` ✓
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Extending stochastics to complex numbers yields quantum math  
    ### Core distinction - try it: amplitudes vs probabilities, and the invisible phase

    A single root state's Born distribution $|\Psi|^2$ is insensitive to a
    **relative phase** $e^{i\varphi}$. That phase looks useless here —
    but Chapter 3 (the double slit) shows it deciding between bright and dark
    fringes when two paths *interfere*.
    """)


@app.cell
def _(mo):
    theta_slider = mo.ui.slider(
        start=0, stop=90, step=1, value=30, label="θ (degrees)", show_value=True
    )
    phi_slider = mo.ui.slider(
        start=0, stop=360, step=5, value=0, label="φ (degrees)", show_value=True
    )
    mo.vstack([theta_slider, phi_slider])
    return phi_slider, theta_slider


@app.cell
def _(mo, np, phi_slider, theta_slider):
    th = np.deg2rad(theta_slider.value)
    ph = np.deg2rad(phi_slider.value)
    amps = np.array([np.cos(th), np.exp(1j * ph) * np.sin(th)])
    probs = np.abs(amps) ** 2

    mo.md(f"""
    $\\Psi = [\\cos\\theta,\\; e^{{i\\varphi}}\\sin\\theta]$ =
    `[{amps[0]:.4f}, {amps[1]:.4f}]`

    $|\\Psi|^2$ = `[{probs[0]:.4f}, {probs[1]:.4f}]`,  column norm =
    `{probs.sum():.10f}`

    Slide $\\varphi$: the probabilities never move. The phase is real but unobservable by direct 
    measurement, only *interference* (Chapter 3) with another amplitude can reveal it.
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ### Validation is not optional

    qpgm checks the isometry condition at construction and **refuses invalid
    tables** — silent normalization bugs in a 30-node network are
    nightmare-grade debugging, so the failure happens up front, loudly.

    Code example:
    ```python
    z = QVar("Z", dim=2)
    try:
        AmplitudeNode(
            name="bad", child=z, parents=[],
            amplitudes=np.array([0.5, 0.5], dtype=np.complex128),  # norm² = 0.5
        )
        outcome = "no error?!"
    except ValueError as e:
        outcome = f"ValueError: {e}"
    ```
    """)


@app.cell
def _(AmplitudeNode, QVar, mo, np):
    z = QVar("Z", dim=2)
    try:
        AmplitudeNode(
            name="bad", child=z, parents=[],
            amplitudes=np.array([0.5, 0.5], dtype=np.complex128),  # norm² = 0.5
        )
        outcome = "no error?!"
    except ValueError as e:
        outcome = f"ValueError: {e}"
    mo.md(f"Building a node with $|0.5|^2 + |0.5|^2 = 0.5 \\neq 1$ gives:\n\n```\n{outcome}\n```")


@app.cell
def _(mo):
    mo.md(r"""
    ### Classical tables embed as $\sqrt{\text{CPT}}$

    Any classical conditional probability table becomes a valid `AmplitudeNode`
    by taking element-wise square roots: $\Psi = \sqrt{P}$. Then $|\Psi|^2 = P$
    automatically satisfies the isometry condition because probability
    distributions are normalized. `from_probabilities` does this for you —
    which is why qpgm can host **purely classical models** (Chapter 2's Monty
    Hall) and quantum models in the same formalism.

    Note the **phase freedom**: $\sqrt{P}$ picks the positive real root, but
    $e^{i\varphi}\sqrt{P}$ is equally valid. Classical structure fixes
    magnitudes, never phases.
    """)


@app.cell
def _(AmplitudeNode, QVar, mo, np):
    weather = QVar("Weather", dim=3)
    cpt = np.array([0.2, 0.3, 0.5])  # P(sun), P(cloud), P(rain)
    weather_node = AmplitudeNode.from_probabilities(
        "weather_prior", child=weather, parents=[], cpt=cpt
    )

    mo.md(f"""
    CPT: `{cpt}` → amplitudes `{np.round(weather_node.data, 4)}`

    Check: $|\\Psi|^2$ = `{np.round(np.abs(weather_node.data) ** 2, 4)}` — the CPT is
    recovered exactly.
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ### Zero columns: structural zeros and `allow_impossible_parents`

    Let's start with what one column *represents*. Fix a parent configuration
    $\Pi$ — say both parents read specific values. The column is the child's
    state *for that particular case*: Exactly what the node's evolution produces
    when the parents are fed those precise values. Physicists write this as
    $U|\Pi\rangle$ ("the evolution $U$ applied to the parent state $|\Pi\rangle$"),
    but the content is simpler than the notation: **in = one parent configuration,
    out = one child state**.

    Here is the crucial point: a physical evolution can never shrink a state
    to nothing. Evolution maps are *norm-preserving* — that is all
    "isometry" means — so a state that goes in with total probability 1
    comes out with total probability 1, always. (This is just the
    conservation of probability from the introduction, applied to one node.)
    An all-zero column, though, has total probability **0**: it assigns no
    amplitude to any child value. A **zero column cannot represent the output
    of a deterministic, norm-preserving evolution** (for an input state that
    is part of the physical domain of that evolution). It is not a state at
    all; it is a hole in the table.

    Yet zero columns have an important and valid job: marking **structural
    zeros**, parent configurations that the *rest of the network* renders
    unreachable — a hole exactly where no probability can ever flow in.
    Note the asymmetry that forces in the design: normalization is a *local*
    property of the node (and we just saw it checked mechanically), but
    reachability is a *global* property of the graph — no node-level check
    can verify it.

    Why not simply pad such columns with an arbitrary normalized vector, as
    classical practice often does? Because the padding **fabricates physics**:
    evidence clamped onto the "impossible" configuration would return a
    nonzero probability that was invented by the padding and is invisible to
    any prior check. A zero column instead makes an explicit assertion —
    *"this configuration cannot occur"* — and querying it correctly yields
    probability 0. Since that assertion can't be machine-verified locally,
    admitting it is opt-in: `allow_impossible_parents=True`, plus a warning.

    Don't worry if this may feel abstract and does not make immediate sense.
    The quantum example in Chapter 3 will shed light on this: the double slit — the
    quantum analog of Chapter 2's Monty Hall belief net — has path variables
    that are anti-correlated *by construction*, and its `Screen` node
    legitimately carries zero columns for the excluded configurations.
    Structural zeros are where the physics of the graph meets the syntax of
    the node.

    One boundary worth knowing: a *partially* subnormalized column is a
    different beast entirely. It has a genuine physical meaning (postselection
    success probability) but no consistent semantics in the coherent amplitude
    formalism — that physics belongs to `QuantumMarkovNode` instruments, which
    we cover below. Hence the rule: **unit norm or exactly zero**; anything in
    between is always an error.
    """)


@app.cell
def _(AmplitudeNode, QVar, mo, np):
    import warnings as _warnings

    c_var, p_var = QVar("C", dim=2), QVar("P", dim=2)
    zero_row_amps = np.zeros((2, 2), dtype=np.complex128)
    zero_row_amps[0, 1] = 1.0  # P=1 column is fine; P=0 column is all zeros

    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        AmplitudeNode("lenient", child=c_var, parents=[p_var],
                      amplitudes=zero_row_amps, allow_impossible_parents=True)
    mo.md(f"""
    With `allow_impossible_parents=True`, the zero column is admitted but warns:

    ```
    {caught[0].message}
    ```
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. `QuantumMarkovNode`: noisy dynamics via Kraus operators

    `AmplitudeNode` describes *coherent* evolution. Real devices decohere:
    the system entangles with an environment we don't track. The most general
    physical evolution of a density matrix is a **CPTP map** (completely
    positive i.e. it sends positive semidefinite matrices to positive semidefinite
    matrices and it is trace-preserving). It is always representable in **Kraus form**:

    $$
    \rho \;\mapsto\; \sum_{y,k} K_{y,k}\, \rho\, K_{y,k}^\dagger,
    \qquad
    \sum_{y,k} K_{y,k}^\dagger K_{y,k} = I
    $$

    The index $y$ is an **emission**: if we *read* it, the map is an
    instrument with outcome $y$; if we marginalize it, the map is a noisy
    channel. The index $k$ labels unobserved environment
    degrees of freedom. ($k$ is the **Kraus index** which equals the **Kraus rank**
    when the representation is minimal). Under the hood qpgm stores all these
    indexes in one tensor:

    ```
    data[y, k, i, j]   with layout (emission, kraus, chi_in, chi_out)
    ```

    **Memory** flows `mem_in` → `mem_out` (dim $\chi$); the emission forms a
    classical record. Chaining these nodes gives a quantum Markov chain /
    hidden quantum Markov model — Chapter 4's subject.

    > **Further reading:**
    > - Nielsen & Chuang, §8.2–8.3 (operator-sum representation)
    > - Monras, Beige & Wiesner, *Hidden Quantum Markov Models and non-adaptive read-out of many-body states* — [arXiv:1002.2337](https://arxiv.org/abs/1002.2337)
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ### ⚠ The transpose layout convention

    qpgm stores `data[y, k]` as the **transpose** of the Kraus matrix you
    write on paper:

    ```
    data[y, k, i, j] = ⟨j| K_{y,k} |i⟩    →    store K[y, k] = M.T
    ```

    (This matches the Einstein convention used by the tensor net compiler: incoming
    memory contracts against the first axis.) Symmetric matrices — $I$, $X$,
    $H$ — are unaffected, which is exactly why this can easily spawn hidden bugs:
    everything works until the first asymmetric operator.

    **Amplitude damping** is
    the canonical asymmetric channel, so let's use it as the litmus test.
    """)


@app.cell
def _(QVar, QuantumMarkovNode, mo, np):
    gamma = 0.3  # decay probability
    # Amplitude damping ON PAPER (standard convention, M[out, in] = <out|M|in>):
    K0_paper = np.array([[1.0, 0.0], [0.0, np.sqrt(1 - gamma)]], dtype=np.complex128)
    K1_paper = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=np.complex128)
    # K1 = sqrt(gamma) |0><1|  — decays |1> -> |0>. NOT symmetric!

    m_in, m_out = QVar("M_in", dim=2), QVar("M_out", dim=2)
    kraus_data = np.zeros((1, 2, 2, 2), dtype=np.complex128)  # (d=1, r=2, in, out)
    kraus_data[0, 0] = K0_paper.T   # <- the .T is the whole point
    kraus_data[0, 1] = K1_paper.T

    damp_node = QuantumMarkovNode(
        name="amp_damp", mem_in=m_in, mem_out=m_out, kraus_ops=kraus_data
    )
    mo.md(f"""
    Amplitude damping with $\\gamma = {gamma}$ built and CPTP-validated ✓

    (No `emission=` passed → a null 1-dimensional emission: a pure channel.
    The Kraus rank is `{damp_node.kraus_var.dim}`.)
    """)
    return K0_paper, K1_paper, damp_node, gamma


@app.cell
def _(K0_paper, K1_paper, damp_node, gamma, mo, np):
    # Physics check: feed in |1><1| (excited state). Correct answer:
    # rho' = gamma |0><0| + (1-gamma) |1><1|.
    # qpgm stores transposes, so recover the acting matrix as data[y,k].T:
    K0_back = damp_node.data[0, 0].T
    K1_back = damp_node.data[0, 1].T
    rho_in = np.diag([0.0, 1.0]).astype(np.complex128)  # |1><1|
    rho_out = K0_back @ rho_in @ K0_back.conj().T + K1_back @ rho_in @ K1_back.conj().T

    # What if we had forgotten the .T at build time? Then K1 acts as
    # sqrt(gamma) |1><0|, which annihilates |1>: population silently vanishes.
    K1_wrong = K1_paper.T
    rho_wrong = K0_paper @ rho_in @ K0_paper.conj().T + K1_wrong @ rho_in @ K1_wrong.conj().T

    mo.md(f"""
    Correct channel (recovered via `.T`):  $\\rho' = {np.round(rho_out, 4).tolist()}$
    — excited population ${1 - gamma}$, ground population ${gamma}$, trace 1 ✓

    If we'd stored the paper matrices **without** transposing:
    $\\rho' = {np.round(rho_wrong, 4).tolist()}$ — trace
    `{np.trace(rho_wrong):.4f}` ≠ 1. The node *still validates* (generally amplitude damping 
    fails validation if untransposed — whereas a unital asymmetric channel, such as a cyclic 
    permutation does pass CPTP validation silently while running backwards!). In a case like
    this the physics is just silently all wrong. 
    """
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Completeness is checked too, as this example illustrates:
    ```python
        a, b, y = QVar("A", dim=2), QVar("B", dim=2), QVar("Y", dim=2)
        bad = np.zeros((2, 1, 2, 2), dtype=np.complex128)
        bad[0, 0] = np.eye(2)
        bad[1, 0] = np.array([[0.0, 1.0], [1.0, 0.0]])
        try:
            QuantumMarkovNode(name="not_cptp", mem_in=a, mem_out=b, emission=y,
                              kraus_ops=bad)
            cptp_outcome = "no error?!"
        except ValueError as e:
            cptp_outcome = f"ValueError: {e}"
    ```
    """)


@app.cell
def _(QVar, QuantumMarkovNode, mo, np):
    # Completeness is checked too: K[0]=I, K[1]=X sums to 2I, not I.
    a, b, y = QVar("A", dim=2), QVar("B", dim=2), QVar("Y", dim=2)
    bad = np.zeros((2, 1, 2, 2), dtype=np.complex128)
    bad[0, 0] = np.eye(2)
    bad[1, 0] = np.array([[0.0, 1.0], [1.0, 0.0]])
    try:
        QuantumMarkovNode(name="not_cptp", mem_in=a, mem_out=b, emission=y,
                          kraus_ops=bad)
        cptp_outcome = "no error?!"
    except ValueError as e:
        cptp_outcome = f"ValueError: {e}"
    mo.md(f"""
    $\\sum_{{y,k}} K^\\dagger K = 2I \\neq I$ (an unnormalized "instrument") is
    rejected: 
    ```
    {cptp_outcome}
    ```
    """)


@app.cell
def _(mo):
    mo.callout(
        mo.md(
            r"""
            **Chapter 1 pitfall card**

            1. **Index order** is `(child, parent_1, parent_2, ...)` for
               `AmplitudeNode` and `(emission, kraus, chi_in, chi_out)` for
               `QuantumMarkovNode`.
            2. **Columns are states**: every parent configuration must be
               unit-norm, or exactly zero as an opt-in structural-zero
               assertion — validation is loud, so build through the errors.
            3. **Kraus transpose**: `data[y,k] = M.T`. Symmetric gates won't
               catch a mistake; test with an asymmetric channel.
            4. **Classical = special case**: `from_probabilities` embeds CPTs as
               $\sqrt{P}$; phases are yours to choose.
            """
        ),
        kind="warn",
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## Exercises

    Try these in a scratch cell (or a copy of this notebook). The test suite
    in `tests/test_core.py` doubles as the answer key.

    1. **Build a CNOT node** with child `T_out` (target) with parents `[C, T_in]`.
       For each parent configuration, the child amplitude should describe
       $X^{C}|t\rangle$. As a simpler first exercise, assume the target starts in $|0\rangle$,
       and construct the resulting controlled state-preparation node. Validate it by hand: why
       is each column normalized?
    3. **Phase engineering**: take the `weather_node` CPT and attach phases
       $e^{i\varphi_j}$ to the amplitudes. Verify it still validates and that
       $|\Psi|^2$ is unchanged. Where would those phases become observable?
    4. **Bit-flip channel**: build `K[0,0] = sqrt(1-p)·I`, `K[0,1] = sqrt(p)·X`
       (both symmetric — no transpose trap), apply it to $|0\rangle\langle 0|$,
       and confirm the flip probability comes out as `p`. Then verify that
       doubling `p` from 0.3 to 0.6 changes $\rho'$ but the map stays CPTP.

    ---

    **Next:** [Chapter 2 — belief networks & the compiler](02_qbn_compiler.py),
    where these nodes become graphs, and graphs become tensor networks.

    **References**
    - R. Tucci, *A Quantum Bayesian Net*, [arXiv:quant-ph/9706039](https://arxiv.org/abs/quant-ph/9706039)
    - Nielsen & Chuang, *Quantum Computation and Quantum Information*, chs. 2, 8
    - Monras, Beige & Wiesner, *Hidden Quantum Markov Models*, [arXiv:1002.2337](https://arxiv.org/abs/1002.2337)
    - qpgm spec: `architecture.md` §3; acceptance tests: `tests/test_core.py`
    """)


if __name__ == "__main__":
    app.run()
