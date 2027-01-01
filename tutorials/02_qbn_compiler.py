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

    return (
        AmplitudeNode,
        QVar,
        QuantumBeliefNet,
        QuimbCompiler,
        mo,
        np,
        query_posterior,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Chapter 2 — Belief Networks & the Tensor Network Compiler

    [Chapter 1](01_core_nodes.py) gave us the building blocks: `QVar` registers, isometric
    `AmplitudeNode` tables, and Kraus-based `QuantumMarkovNode` steps. This
    chapter assembles them into **graphs**, and graphs into **tensor networks**
    that a computer can contract.

    Our first running example is fully classical — the **Monty Hall problem** — which
    is a deliberate choice: it ensures that every concept here (DAGs, evidence, intervention, tensor
    contraction) shows up without any quantum notation. Understanding reasoning with classical conditional
    probabilities is a requivisit to comprehend how this extends into the quantum domain. So in Chapter 3
    we then reuse the *same three-node motif* quantum-mechanically, and show how this suffices to encode
    the double slit experiment.

    **In this chapter you will learn:**
    1. How a `QuantumBeliefNet` stores a probabilistic belief (Bayesian) network and polices its DAG structure
    2. How to solve the riddle **by hand** — enumerate the worlds, cross out
       what the evidence contradicts, then renormalize
    3. How `QuimbCompiler` turns a graph into a tensor network — in two modes:
       single-sided **coherent** (amplitudes) and doubled **decohered** (density matrices)
    4. How evidence becomes projectors, and posteriors become contractions (`query_posterior`)
    5. Pearl's **seeing vs doing**: why `do(X)` is not conditioning on `X`
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. `QuantumBeliefNet`: graphs of local tables

    A **belief network** factorizes a joint distribution over a directed
    acyclic graph (DAG): each node contributes one local table conditioned on
    its parents, and the joint is the product. The quantum version keeps the
    graph and swaps probabilities for amplitudes:

    $$
    P(x_1,\dots,x_n) = \prod_i P(x_i \mid \text{pa}_i)
    \qquad\longrightarrow\qquad
    \Psi(x_1,\dots,x_n) = \prod_i \Psi_i(x_i \mid \text{pa}_i)
    $$

    **The game.** Behind one of 3 doors is a prize (`P`). You pick door 0
    (`C`, fixed). The host Monty (`M`) opens a door that is *neither the prize
    nor your choice* — when both goat doors are available he flips a fair coin.
    Should you switch to the remaining door?

    > **Further reading:**
    > - J. Pearl, *Causality*, §1.3 (belief networks & interventions)
    > - Koller & Friedman, *Probabilistic Graphical Models*, ch. 3
    > - vos Savant's original column and the furor it caused: [Monty Hall problem](https://en.wikipedia.org/wiki/Monty_Hall_problem)
    """)


@app.cell
def _(mo):
    from pathlib import Path as _Path

    mo.vstack([
        mo.image(
            src=_Path(__file__).parent / "assets" / "Monty_Hall_Doors.jpeg",
            width=420,
        ),
        mo.md("The Monty Hall stage")
    ])


@app.cell
def _(AmplitudeNode, QVar, QuantumBeliefNet, mo, np):
    P, C, M = QVar("P", dim=3), QVar("C", dim=3), QVar("M", dim=3)

    # Prize: uniform prior over 3 doors (a root node)
    node_P = AmplitudeNode.from_probabilities(
        "Prize", child=P, parents=[], cpt=np.full(3, 1.0 / 3.0))

    # Choice: you deterministically pick door 0 (also a root)
    node_C = AmplitudeNode.from_probabilities(
        "Choice", child=C, parents=[], cpt=np.array([1.0, 0.0, 0.0]))

    # Monty: uniform over doors that are neither the prize nor your choice
    prob_M = np.zeros((3, 3, 3))  # (child=M, P, C)
    for p in range(3):
        for c in range(3):
            valid = [m for m in range(3) if m != p and m != c]
            for m in valid:
                prob_M[m, p, c] = 1.0 / len(valid)
    node_M = AmplitudeNode.from_probabilities(
        "Monty", child=M, parents=[P, C], cpt=prob_M)

    qbn = QuantumBeliefNet([node_P, node_C, node_M])

    structure = "\n".join(
        f"- `{n.name}`: child {n.child.name} <- parents "
        f"{[p.name for p in n.parents] or '(root)'}"
        for n in qbn.nodes)
    mo.md(f"**Graph structure:**\n{structure}")
    return C, M, P, node_C, node_P, qbn


@app.cell
def _(AmplitudeNode, QVar, QuantumBeliefNet, mo, np):
    # The container polices the DAG: try to close a cycle A -> B -> A.
    A_v, B_v = QVar("A", dim=2), QVar("B", dim=2)
    eye = np.eye(2, dtype=np.complex128)
    cyclic = QuantumBeliefNet(
        [AmplitudeNode("nA", child=A_v, parents=[], amplitudes=np.array([1.0, 0.0]))])
    cyclic.add_node(AmplitudeNode("nB", child=B_v, parents=[A_v], amplitudes=eye))
    try:
        cyclic.add_node(AmplitudeNode("nA2", child=A_v, parents=[B_v],
                                      amplitudes=eye))
        cycle_outcome = "no error?!"
    except ValueError as e:
        cycle_outcome = f"ValueError: {e}"
    mo.md(f"""
    `add_node` runs a topological (Kahn) check and **rolls back** on a cycle:

    ```
    {cycle_outcome}
    ```
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Solve it by hand first: enumerate the worlds

    Before any tensor machinery, the riddle falls to **elementary reasoning**:
    list every world the rules allow, cross out the worlds your evidence
    contradicts, and renormalize what survives. This is exactly what a
    classical enumeration engine does (the original quantum-fog notebook
    printed these rows as "stories") — and it is worth doing once by hand,
    because everything the compiler does later is this same arithmetic,
    organized to scale.
    """)


@app.cell
def _(mo):
    import matplotlib.pyplot as plt

    fig_dag, ax_dag = plt.subplots(figsize=(4.2, 2.6))
    pos = {"P": (0.0, 1.0), "C": (2.0, 1.0), "M": (1.0, 0.0)}
    label = {"P": "Prize", "C": "Choice", "M": "Monty"}
    for v, (px, py) in pos.items():
        ax_dag.add_patch(plt.Circle((px, py), 0.26, fc="#dbeafe", ec="black",
                                    zorder=2))
        ax_dag.text(px, py, f"{v}\n({label[v]})", ha="center", va="center",
                    fontsize=9, zorder=3)
    for src in ["P", "C"]:
        ax_dag.annotate("", xy=pos["M"], xytext=pos[src],
                        arrowprops=dict(arrowstyle="-|>", lw=1.5,
                                        shrinkA=20, shrinkB=20))
    ax_dag.set_xlim(-0.6, 2.6)
    ax_dag.set_ylim(-0.6, 1.6)
    ax_dag.set_aspect("equal")
    ax_dag.axis("off")
    fig_dag.tight_layout()

    mo.vstack([
        mo.md("The belief net itself — two independent roots feeding one "
              "collider:"),
        fig_dag,
    ])


@app.cell
def _(mo, np, qbn):
    from fractions import Fraction

    # Joint P(p, c, m) = P(p) * P(c) * P(m|p,c), read straight off the tables
    tabP = np.abs(qbn.get_node("P").data) ** 2
    tabC = np.abs(qbn.get_node("C").data) ** 2
    tabM = np.abs(qbn.get_node("M").data) ** 2  # axes (m, p, c): child first!
    joint = np.einsum("p,c,mpc->pcm", tabP, tabC, tabM)

    story_rows = []
    for i_p in range(3):
        for i_c in range(3):
            for i_m in range(3):
                if joint[i_p, i_c, i_m] > 1e-12:
                    story_rows.append(
                        (i_p, i_c, i_m, joint[i_p, i_c, i_m]))

    def _frac(x):
        return str(Fraction(x).limit_denominator())

    table = "\n".join(
        ["| Prize | Choice | Monty | probability |", "|---|---|---|---|"]
        + [f"| {p} | {c} | {m} | {_frac(w)} |" for p, c, m, w in story_rows])

    # The detective work: keep only worlds where Monty opened door 2
    survivors = [(p, w) for p, c, m, w in story_rows if m == 2]
    total = sum(w for _, w in survivors)
    post_by_hand = {p: w / total for p, w in survivors}

    mo.md(f"""
    Every world with nonzero probability ({len(story_rows)} stories, since
    your choice is fixed at door 0):

    {table}

    Now the reasoning that solves the riddle. **Cross out** every world where
    Monty did not open door 2. Two survive:

    - prize behind **your** door: weight {_frac(survivors[0][1])} — Monty had
      *two* goat doors and picked door 2 only half the time
    - prize behind the **other** door: weight {_frac(survivors[1][1])} —
      Monty was *forced* to open door 2 (the only legal move)

    Renormalize (surviving total {_frac(total)}):
    $P(\\text{{stay}}) = {_frac(post_by_hand[0])}$,
    $P(\\text{{switch}}) = {_frac(post_by_hand[1])}$. The forced move is
    twice as compatible with the evidence as the chosen one — **switching
    wins 2/3 of the time**. Note that we never needed Bayes' rule as a
    formula: conditioning *is* cross-out-and-renormalize.
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. The compiler: graphs → tensor networks

    `QuimbCompiler` turns each node's table into a `quimb` tensor, wired
    together along shared variable indices. There are **two compilation
    modes**, and choosing between them is the central design decision:

    * **Coherent** (`to_coherent_tn`): one tensor per node, one wire per
      variable. Contracting with evidence vectors $\langle e|$ on some wires
      leaves the *amplitude* $\langle e \mid \Psi\rangle$ — phases intact,
      interference possible. (Chapter 3 lives here.)
    * **Decohered** (`to_decohered_tn`): every node is **doubled** into a ket
      copy and a complex-conjugated bra copy, because Born-rule probabilities
      are $|\Psi|^2$: every variable gets a `X_ket` and an `X_bra` wire —
      together they carry a *density matrix*, not a state vector.

    For each variable, the compiler must then decide what to do with its two
    wires:

    | routing | meaning |
    |---|---|
    | **query var** | leave both wires open — they become the output $\rho$ |
    | **evidence var** | clamp with projectors $\langle e |$ (ket) and $| e\rangle$ (bra) |
    | **latent var** | fuse the wires (`reindex` bra → ket): sum over $x$ of $\rho_{xx}$ — a **partial trace**, which destroys interference |
    | **coherent var** | keep the wires *distinct* and sum them independently — interference survives |

    The default latent trace is why classical behavior is automatic: unless
    you explicitly ask for coherence, everything decoheres.
    """)


@app.cell
def _(QuimbCompiler, mo, qbn):
    tn = QuimbCompiler.to_decohered_tn(qbn, query_vars=["P"])
    fig = tn.draw(return_fig=True)
    mo.vstack([
        mo.md(f"""
        The compiled network: {len(tn.tensors)} tensors
        (3 nodes × ket/bra + the index fusions), hyper-indices
        `{tn.get_hyperinds()}` where fused wires fan out.
        """),
        fig,
    ])


@app.cell
def _(mo, np, qbn, query_posterior):
    # The query: where is the prize, given Monty opened door 2?
    opened_door_2 = np.array([0.0, 0.0, 1.0], dtype=np.complex128)
    rho_P, prob_evidence = query_posterior(
        qbn, ["P"], evidence={"M": opened_door_2})

    mo.md(f"""
    ## 4. The answer, by contraction

    `query_posterior(qbn, ["P"], evidence={{"M": door_2}})` compiles the
    decohered network, clamps `M`, contracts everything else, and returns
    $(\\rho_P,\\; P(\\text{{evidence}}))$:

    - **Posterior over the prize door:** `{np.round(np.real(np.diag(rho_P)), 4)}`
      → door 0 (yours): $1/3$, door 1 (the switch): $2/3$, door 2 (opened): $0$
    - **P(Monty opens door 2):** `{prob_evidence:.4f}`

    **Always switch.** Monty's action is *informative* because the rules force
    his hand: when the prize is behind door 1, he *must* open door 2, but when
    it's behind your door he opens door 2 only half the time. Seeing door 2
    opened is therefore twice as compatible with the prize being elsewhere.
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ### Try it: a biased host

    The $1/3$–$2/3$ split depended on Monty's fair coin. Suppose that when
    both goat doors are available (prize = your door), Monty opens the
    **higher-numbered** one with probability $q$ instead of $1/2$. Bayes:
    opening door 2 then carries less evidence, and the posterior becomes

    $$
    P(P \mid M{=}2) = \frac{1}{1+q}\,(q,\; 1,\; 0)
    $$

    Slide $q$ toward 1: if Monty opens door 2 *whenever he can*, seeing it
    opened tells you nothing, and the posterior relaxes to $(1/2, 1/2, 0)$.
    The belief net makes this visible because the bias is a *parameter of a
    node*, not a tweak to the inference code.
    """)


@app.cell
def _(mo):
    q_slider = mo.ui.slider(
        start=0.05, stop=1.0, step=0.05, value=0.5,
        label="q (host bias toward door 2)", show_value=True,
    )
    q_slider
    return (q_slider,)


@app.cell
def _(
    AmplitudeNode,
    C,
    M,
    P,
    QuantumBeliefNet,
    mo,
    node_C,
    node_P,
    np,
    q_slider,
    query_posterior,
):
    q = q_slider.value
    prob_M_biased = np.zeros((3, 3, 3))
    for pp in range(3):
        for cc in range(3):
            valid_b = [mm for mm in range(3) if mm != pp and mm != cc]
            if len(valid_b) == 1:
                prob_M_biased[valid_b[0], pp, cc] = 1.0
            else:  # two goat doors: bias q toward the higher-numbered one
                prob_M_biased[valid_b[1], pp, cc] = q
                prob_M_biased[valid_b[0], pp, cc] = 1.0 - q
    biased_qbn = QuantumBeliefNet([
        node_P, node_C,
        AmplitudeNode.from_probabilities("Monty", child=M, parents=[P, C],
                                         cpt=prob_M_biased),
    ])
    rho_biased, _ = query_posterior(
        biased_qbn, ["P"],
        evidence={"M": np.array([0.0, 0.0, 1.0], dtype=np.complex128)})
    post = np.real(np.diag(rho_biased))
    mo.md(f"""
    $q = {q:.2f}$ → posterior over prize door:
    **({post[0]:.3f}, {post[1]:.3f}, {post[2]:.3f})**
    (theory: $q/(1+q) = {q/(1+q):.3f}$, $1/(1+q) = {1/(1+q):.3f}$, $0$)
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Seeing vs doing: `do()` is not conditioning

    Run the query two ways and compare:

    * **Seeing** $M{=}2$ (evidence): you *learn* from Monty's rule-following
      behavior — the posterior shifts to $(1/3, 2/3, 0)$.
    * **Doing** $M{=}2$ (`qbn.do(...)`): you *sever* Monty's edges to $P$ and
      $C$ and force door 2 open regardless of the rules. Monty's action now
      carries no information about the prize, and the posterior stays uniform.

    This is Pearl's distinction between observation and intervention — and it
    only exists because the graph is a DAG of *mechanisms*, not just a joint
    distribution. Confusing the two is the classic causal-inference fallacy.

    > **Further reading:** J. Pearl, *The Book of Why*, chs. 1–4;
    > [do-calculus](https://en.wikipedia.org/wiki/Causal_model#Do-calculus)
    """)


@app.cell
def _(mo, np, qbn, query_posterior):
    door_2 = np.array([0.0, 0.0, 1.0], dtype=np.complex128)

    rho_see, _ = query_posterior(qbn, ["P"], evidence={"M": door_2})
    qbn_do = qbn.do({"M": door_2})  # sever M's parents, force M=2
    rho_do, _ = query_posterior(qbn_do, ["P"])

    mo.md(f"""
    | query | posterior over $P$ |
    |---|---|
    | **see** $M=2$ (evidence) | `{np.round(np.real(np.diag(rho_see)), 4)}` |
    | **do** $M=2$ (intervention) | `{np.round(np.real(np.diag(rho_do)), 4)}` |

    `do()` returns a *new* `QuantumBeliefNet` with the intervened node replaced
    by a fixed root state — inference then runs unchanged.
    """)


@app.cell
def _(QuimbCompiler, mo, np, qbn):
    # Coherent teaser: the same network, single-sided. One full configuration
    # (P=0, C=0, M=1) has amplitude sqrt(1/3) * 1 * sqrt(1/2).
    ket = lambda i: np.eye(3, dtype=np.complex128)[i]
    tn_coh = QuimbCompiler.to_coherent_tn(
        qbn, evidence={"P": ket(0), "C": ket(0), "M": ket(1)})
    amp = complex(tn_coh.contract(output_inds=()))
    expected = np.sqrt(1.0 / 3.0) * np.sqrt(0.5)
    mo.md(f"""
    ## 6. A peek at coherent mode

    Compiling single-sided and clamping a *complete* configuration
    $(P=0, C=0, M=1)$ returns an **amplitude**, not a probability:

    - contraction: `{amp:.6f}` — theory: $\\sqrt{{1/3}}\\cdot\\sqrt{{1/2}} = {expected:.6f}$ ✓
    - $|amp|^2 = {abs(amp)**2:.6f}$ is the joint probability of that one configuration

    With *partial* evidence, amplitudes from different configurations **add
    before squaring** — and with the right phases they can cancel entirely.
    That cancellation (interference) is invisible to everything we did today:
    it is exactly what Chapter 3's double slit exploits.
    """)


@app.cell
def _(mo):
    mo.callout(
        mo.md(r"""
        **Chapter 2 pitfall card**

        1. **Index order in CPTs**: `(child, parent_1, parent_2, ...)` —
           `prob_M[m, p, c]`, not `[p, c, m]`.
        2. **Evidence vectors are amplitudes-space projectors**: basis kets
           `[0, ..., 1, ..., 0]`, complex dtype.
        3. **Latent = traced by default**: the compiler destroys coherence
           unless you name `coherent_vars` — classical answers are automatic.
        4. **`do()` mutates nothing**: it returns a new graph; the original
           is untouched.
        """),
        kind="warn",
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## Exercises

    1. **Marginalize the choice.** Change `node_C` to a uniform prior and
       verify the posterior given $M{=}2$ is still $(1/3, 2/3, 0)$. Why must
       that happen by symmetry?
    2. **Clumsy Monty.** With probability $\epsilon$ Monty slips and opens a
       door uniformly at random (possibly revealing the prize!). Modify
       `prob_M` and watch the switch advantage erode as $\epsilon \to 1$.
       (Answer key pattern: `tests/test_compiler.py::_build_monty_hall_qbn`.)
    3. **Verify the fusion semantics.** Compile the Monty Hall net twice —
       default, and with `coherent_vars=["P"]` — and contract both fully with
       no evidence. Both must give 1.0, but inspect the open indices: which
       wires stay split? (`tests/test_compiler.py` has the pattern.)
    4. **do() vs evidence on the biased host.** Take your $q \neq 1/2$ network
       from the slider cell: does `do(M=2)` still give a uniform posterior?
       Why?

    ---

    **Next:** [Chapter 3 — coherence, interference & the double slit](03_double_slit.py):
    the same three-node motif, promoted to quantum amplitudes.

    **References**
    - J. Pearl, *Causality* (§1.3) and *The Book of Why* (chs. 1–4)
    - Koller & Friedman, *Probabilistic Graphical Models*, ch. 3
    - R. Tucci, *A Quantum Bayesian Net*, [arXiv:quant-ph/9706039](https://arxiv.org/abs/quant-ph/9706039)
    - qpgm spec: `architecture.md` §4–6; acceptance tests: `tests/test_compiler.py`, `tests/test_graphs.py`, `tests/test_exact.py`
    """)


if __name__ == "__main__":
    app.run()
