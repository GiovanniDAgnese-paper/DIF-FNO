# Novelty check (Phase 2)

Written 2026-12-23, before any of the new results was folded into the paper.
Method: targeted searches (arXiv, Google, publisher pages, proceedings) for the
closest work in eight areas, through December 2026, with every load-bearing
entry opened and read at the abstract or better.  This was a **directed search,
not a systematic review**; it cannot prove that nothing closer exists, and a
submission to a top venue should be preceded by one more pass by the author
(and, ideally, by reviewers' reactions).

## The claims, and what is already published

### C1. Adaptive coordinates and meshes for neural operators

**Not new.**  Geo-FNO (Li, Huang, Liu, Anandkumar, JMLR 2023) learns an
end-to-end deformation that induces an adaptive mesh and explicitly frames it
with moving-mesh methods (Huang and Russell's book).  Since then the idea has
spread: the Adaptive Coordinate Transform block learns data-dependent coordinate
systems as a plug-and-play module for several operator architectures
(arXiv 2605.06203, Liu et al., May 2026); GA-AMNO builds input-dependent adaptive
meshes with physics-informed relocation indicators and gauge-aware feature
transport (arXiv 2609.15620, Sep 2026); CATO learns a latent chart for
geometry-adaptive attention with an approximation result under chart
perturbations (arXiv 2605.09016, May 2026); mesh-mover networks adapt meshes for
classical solvers (MM-PDE, ICLR 2024, arXiv 2312.05583; UM2N, NeurIPS 2024
spotlight, arXiv 2407.00382; DAM, arXiv 2607.11974).  **The paper must not claim
adaptivity itself as the contribution.**  Its claim is the *kind* of chart: the
repository's chart is closed-form, computed at inference from the operator's own
first prediction, has **no parameters and no training data of its own**, is
exactly invertible, and cannot fold by construction (T4).  In r-adaptive
DeepONet (Zhu, Chen, Deng, arXiv 2408.04157; Numer. Math. Theory Methods Appl.
2025) the equidistributed chart is *precomputed from the ground-truth solution*
and then a separate DeepONet is trained to predict it -- supervised chart
learning; in Geo-FNO, ACT and GA-AMNO the transform is learned end to end and
nothing guarantees invertibility.  The closed-form, parameter-free, inference-time
chart with an a-priori bound on its distortion has, in this search, no counterpart.

### C2. Exact leading constants for uniform, shared and per-sample meshes (T1)

**Partially new.**  The optimality of monitor functions for interpolation error
is classical moving-mesh theory: the optimal monitor for interpolation in
W^{l,p} is quoted as Proposition 1 of MM-PDE and comes from Huang and Russell's
*Adaptive Moving Mesh Methods* (Springer 2010) and earlier work (Budd, Huang,
Russell, *Acta Numerica* 2009 review; Carey and Dinh, SIAM J. Numer. Anal. 1985,
optimal grading; Huang and Sun, SIAM J. Sci. Comput. 2003, variational mesh
adaptation error estimates and monitor functions; Chen, Sun and Xu, Math. Comp.
2007, optimal Lp interpolation on metric-equidistributed meshes).  What the repository adds is the *exact finite-N
leading constant* with the three quasi-norms (2 and 2/5) and the ordering
uniform >= shared >= per-sample with the translation-invariance special case
(shared gain 1).  The paper should present T1 as a refinement of classical
results, not as a new theory of optimal meshes.

### C3. The floor for linear decoders, and the mesh x decoder cross (T2)

**The bound is standard; the cross is new.**  That an operator outputting nodal
values reconstructed linearly is confined to a fixed finite-dimensional space,
with error >= dist(u, V) for every value of the weights, is textbook linear
approximation (Eckart-Young); linear-reconstruction lower bounds for
operator learning are the subject of Lanthaler, Molinaro, Hadorn, Mishra (ICLR
2023) and motivate r-adaptive DeepONet's "foundational lower bound".  What the
search did not find anywhere is the *crossed experimental answer*: on the same
data, the per-sample mesh helps the linear decoder (36%, 1-D) and does nothing
or harms the nonlinear decoder -- the interaction, not the two effects separately.
r-adaptive DeepONet uses interpolation (a linear decoder) plus a mesh, which is
consistent with our finding, but no work states or measures the interaction.

### C4. A priori safety: no folding by construction (T4), wrong-monitor cost (T5)

**New in this context, elementary in itself.**  Mesh tangling is a known failure
mode of moving-mesh methods (Budd et al. 2009), Geo-FNO *measures* folding
(its re-implementation here does too), UM2N lists inverted elements as a
robustness issue, and MM-PDE trains through a Monge-Ampere loss without a
guarantee.  None of the closest works proves that their learned mesh cannot
fold.  The repository's bounds are elementary consequences of the tanh blending;
the contribution is that the guarantee holds for **any** weights and **any**
input, including untrained and out-of-distribution cases, at zero cost.

### C5. Certifying the trained chart (T6)

**The technique exists; the quantity and the exactness are new.**  Interval
arithmetic on Jacobian determinants to verify invertibility of smooth networks
is established (Liang, Ren, Liu, Wang, Yang, Xue, arXiv 2210.04175, 2022 --
homeomorphism via det != 0 by interval arithmetic); certified function-space
norms of networks by interval arithmetic are Gründler, Maibaum, Petersen
(arXiv 2603.06431, 2026); certification of neural operators across resolutions
by function-space IBP/CROWN is Hsiang, George, Anandkumar (arXiv 2611.09038,
Nov 2026).  **T6 must be presented as a different quantity**: those works bound
network outputs or norms; the repository certifies the *geometry of the mesh map*
(the infimum of det J at the trained parameters), and it does so with **exact
rational arithmetic on a grid** (no over-approximation slack) plus one lower
bound valid for every resolution above a threshold.  The claim "resolution-
independent certification is new" must be dropped: Hsiang et al. certify across
resolutions in function space; what is new here is the certified object
(non-folding of the chart) and the exactness on the grid.

### C6. Knothe-Rosenblatt as the unique equidistributing triangular chart (T3)

**A corollary of classical results.**  The KR rearrangement (Rosenblatt 1952;
Knothe 1957) is the unique increasing triangular map between absolutely
continuous measures (Bogachev, Kuznetsov, Shaposhnikov 2005; transport-map
literature, e.g. Baptista, Marzouk, Zahm, Found. Comput. Math. 2024).  T3 is
the observation that *equidistribution of a monitor density* pins down the
same map; the paper must cite the transport-map line and present T3 as the link
between the two literatures, not as a new uniqueness theorem.

### C7. The benchmarks

* The 1-D Burgers benchmark with per-sample shocks: standard equations, but the
  *crossed protocol* (same data, initialisation and order across mesh x decoder
  arms, paired seeds) is the repository's own and is good practice, not a
  novelty claim.
* The 2-D travelling shock with a closed-form solution whose direction, speed
  and width are drawn per input: not found in this form.  It is a simple
  construction and should be offered as a benchmark, not as a theoretical
  contribution.
* The random-domain screened-Poisson benchmark (one domain per sample):
  screened Poisson on random domains is classical in numerics; as a
  *per-sample-geometry operator benchmark* with the crossed protocol it is, in
  this search, the repository's.

### C8. The negative results themselves

No prior work was found that reports crossed negative results of this kind
(per-sample meshes **worse** than uniform on a benchmark built for them;
+18-22% on random domains; no nonlinear-decoder gain on sharp solutions).
GA-AMNO, ACT, CATO and r-adaptive DeepONet report improvements only.  The honest
negatives are therefore among the citable contributions -- and they are also the
reason a preregistration matters.

## What must change in the paper as a consequence

1. Related work gains: Geo-FNO (already), r-adaptive DeepONet, ACT, GA-AMNO,
   CATO, Cut-DeepONet (arXiv 2605.19823 -- discontinuity locations predicted and
   cut away; an alternative remedy for sharp features), WHNO (arXiv 2511.07347 --
   Walsh-Hadamard bases for discontinuous coefficients), UM2N, MM-PDE, the
   certification line (Hsiang et al.; Gründler et al.; Liang et al.), and the
   classical theory (Budd-Huang-Russell 2009; Huang-Sun 2007; Carey-Dinh 1985,
   already present).
2. Claim adjustments:
   * "certified" language scoped to the chart's det J, citing Hsiang et al. for
     operator output certification and Liang et al. for network invertibility;
   * T1/T3 framed as refinements/corollaries of classical results;
   * no sentence may imply that adaptive coordinates for operators are new.
3. The contribution statement leads with what the search supports: a
   parameter-free, closed-form, certifiably non-folding chart; the mesh x
   decoder interaction (positive and negative); the preregistered 2-D
   replication; and the certified-at-trained-parameters guarantee.

## Bibliographic details to re-verify at submission time

Verified here against arXiv/publisher pages: 2408.04157 (Zhu, Chen, Deng;
NMTMA 2025), 2605.06203 (Liu et al.), 2609.15620 (GA-AMNO, no author list read
-- verify), 2605.09016 (Cheng, Wang, Schönlieb, Aviles-Rivero), 2605.19823
(Cut-DeepONet, verify author list at submission), 2511.07347 (WHNO, verify),
2407.00382 (UM2N, Zhang et al., NeurIPS 2024 spotlight), 2312.05583 (MM-PDE,
Hu, Wang, Ma, ICLR 2024), 2206.03551 (NOMAD, Seidman, Kissas, Perdikaris,
Pappas), 2210.04175 (Liang et al.), 2611.09038 (Hsiang, George, Anandkumar),
2603.06431 (Gründler, Maibaum, Petersen).  **Not re-verified this session**
(trusted from the repository's existing bibliography, verify at submission):
Geo-FNO's JMLR volume/article/page numbers; the exact ICLR 2023 details of
Lanthaler et al.; Baptista et al.'s volume/pages; Carey-Dinh pages;
Huang-Sun 2007 pages; Budd et al. Acta Numerica 2009 pages (1-131 confirmed in
the search result).
