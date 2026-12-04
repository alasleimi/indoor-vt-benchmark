import katex from '/vendor/katex/katex.mjs';
const math = tex => katex.renderToString(tex, {displayMode:true, throwOnError:true, trust:false});
const eq = tex => `<div class="finisher-equation">${math(tex)}</div>`;

export function sappRefinementExplanation(matcher) {
  const assignment = matcher === 'hungarian'
    ? `<p>Hungarian assignment chooses a maximum-cardinality, one-to-one set M of peak/VT pairs minimizing the sum of the initial costs. If there are n query peaks and K VTs, |M| = min(n,K). There is no unmatched penalty or crossing veto, and windows are not recomputed inside this assignment.</p>
      ${eq(String.raw`M^{(t)}=\arg\min_{M:\,|M|=\min(n,K)}\sum_{(a,k)\in M}c_{ak}^{(t)},\quad\text{each }a\text{ and }k\text{ used at most once}`)}`
    : `<p>MPUrge repeatedly finds mutual minimum-cost peak/VT pairs. It orders these by increasing cost, accepts pairs that do not cross an already accepted pair in sorted range order, removes both endpoints of every mutual pair (including rejected crossings), then recomputes windows and costs on the remaining peaks. Ties use original peak indices. This can leave some query peaks unmatched.</p>`;
  return `<section class="reconstruction-algorithm"><h3>SAPP → SMART-LEA: update the receiver position</h3>
    <p>The supplied VT positions stay fixed. SAPP provides the initial receiver position x⁽⁰⁾. For each AP separately, qₐ is measured query range a, vₖ is supplied VT k, and x⁽ᵗ⁾ is the current 3D receiver position.</p>
    <ol class="algorithm-steps">
    <li><h4>Predict ranges from the current position</h4>
      ${eq(String.raw`\widehat r_k^{(t)}=\|x^{(t)}-v_k\|_2`)}
      <p>Sort measured and predicted ranges independently to construct their local range patterns.</p></li>
    <li><h4>Compute the matching cost</h4><p>For offsets u = −h,…,h, define Wₐ(u) = qₐ₊ᵤ − qₐ and Vₖ(u) = r̂ₖ₊ᵤ − r̂ₖ in their sorted arrays. Missing window entries use the nearest endpoint, extended by tiny machine-precision increments. The unnormalized pattern discrepancy is:</p>
      ${eq(String.raw`P_{ak}=\sum_{-h\le u<v\le h}\left|(W_a(u)-V_k(u))-(W_a(v)-V_k(v))\right|`)}
      ${eq(String.raw`c_{ak}^{(t)}=\alpha\,|q_a-\widehat r_k^{(t)}|+(1-\alpha)P_{ak}`)}
      <p>α is the range weight; h is the half-window. Both are calibrated. With α = 1 the pattern term vanishes and h is inactive. Peak unification is disabled.</p></li>
    <li><h4>Choose one-to-one associations within each AP</h4>${assignment}<p>AP A peaks can only match AP A VTs; likewise for B.</p></li>
    <li><h4>Minimize squared range errors for one receiver position</h4>
      ${eq(String.raw`x^{(t+1)}\approx\arg\min_{x\in\mathbb R^3}\sum_{b\in\{A,B\}}\sum_{(a,k)\in M_b^{(t)}}\big(\|x-v_{bk}\|_2-q_{ba}\big)^2`)}
      <p>b denotes the AP. Nonlinear least squares starts at x⁽ᵗ⁾, uses all accepted pairs with equal weight, and has a 100-evaluation numerical cap. The solver requires at least four anchors with noncoplanar geometry. SAPP visibility, clutter probabilities and likelihood are not part of this range objective.</p></li>
    <li><h4>Repeat for the calibrated number of updates</h4><p>Use 1, 2 or 4 matching/position updates. If any update has no matches or fails the geometry/solver checks, return the original SAPP position. These fallbacks remain in the errors. A successful update is not guaranteed to improve true localization error or SAPP likelihood.</p></li>
    </ol><p>SAPP and VT settings are frozen; only α, h and update count are calibrated on the full noiseless calibration set. The final settings are reused unchanged across noise levels and obstacle layouts.</p></section>`;
}

export function sappExplanation() {
  return `<section class="reconstruction-algorithm"><h3>SAPP: position from a spatial Poisson intensity</h3>
  <p>For one AP, let <b>xᵢ ∈ ℝ³</b> be survey position i, <b>rᵢₐ</b> its measured peak a,
  <b>vₖ</b> a supplied VT, and <b>qₐ</b> a query peak. The unknown receiver position is <b>x ∈ ℝ³</b>.
  Every AP has its own VTs, responsibilities and intensity. Their log likelihoods are added.</p>
  <ol class="algorithm-steps">
  <li><h4>Obtain the VT map from the injected reconstructor</h4><p>Reuse the supplier's saved reconstruction of the
  empty-room survey at this noise level and realization. Ground truth is a separately labeled oracle control.
  SAPP does not require an AP coordinate or an initial receiver estimate.</p></li>
  <li><h4>Compute soft survey peak responsibilities</h4><p>Let Kₛ,ν(r; μ) be the Student-t density with scale s and ν degrees of freedom,
  normalized on [0,R], where R is the range limit. Let uₖ be the global expected count for source k and c the global clutter count.</p>
  ${eq(String.raw`\rho_{iak}=\frac{u_k K_{s,\nu}(r_{ia};\|x_i-v_k\|)}{c/R+\sum_l u_l K_{s,\nu}(r_{ia};\|x_i-v_l\|)},\qquad b_{ia}=\frac{c/R}{c/R+\sum_l u_l K_{s,\nu}(r_{ia};\|x_i-v_l\|)}`)}
  <p>Sum responsibilities over the peaks to obtain nᵢₖ = Σₐρᵢₐₖ. Alternate these assignments with the global count updates:</p>
  ${eq(String.raw`u_k\leftarrow\operatorname{clip}\!\left(\frac{\sum_i n_{ik}+a_u}{N+e_u},u_{\min},u_{\max}\right),\quad c\leftarrow\operatorname{clip}\!\left(\frac{\sum_{ia} b_{ia}+a_c}{N+e_c},c_{\min},c_{\max}\right)`)}
  <p>N is the number of survey receivers. aᵤ/a꜀ are count pseudocounts and eᵤ/e꜀ their prior exposures.
  Initial counts, iteration count, priors and all four clipping bounds are explicit parameters.
  Residual responsibilities bᵢₐ are recomputed using the final global counts.</p></li>
  <li><h4>Interpolate visibility and unexplained survey peaks</h4>
  <p>h equals the selected bandwidth factor times the median nearest-neighbor survey spacing.
  Wᵢ(x) = exp(−‖x−xᵢ‖²/(2h²)), η is the global-prior weight, and Z(x) = ΣᵢWᵢ(x)+η.</p>
  ${eq(String.raw`\lambda_k(x)=\operatorname{clip}\!\left(\frac{\sum_i W_i(x)n_{ik}+\eta u_k}{Z(x)},u_{\min},u_{\max}\right)`)}
  ${eq(String.raw`B(r\mid x)=\frac{\sum_iW_i(x)\sum_a b_{ia}K_{s,\nu}(r;r_{ia})+\eta\,N^{-1}\sum_{ia}b_{ia}K_{s,\nu}(r;r_{ia})}{Z(x)}`)}
  <p>B is the residual range density; its integral B₀(x) uses the same expression with each normalized kernel replaced by 1.
  The learned fingerprints always come from the empty reference survey. Obstacle queries never become references.</p></li>
  <li><h4>Evaluate the explicitly defined finite-set likelihood</h4><p>κ controls residual density,
  sᵥ is the survival fraction, and ξ is the innovation peak count. For each AP:</p>
  ${eq(String.raw`D(r\mid x)=\sum_k\lambda_k(x)K_{s,\nu}(r;\|x-v_k\|)+\kappa B(r\mid x),\quad I(x)=\sum_k\lambda_k(x)+\kappa B_0(x)`)}
  ${eq(String.raw`\ell(x)=-s_vI(x)-\xi+\sum_{a}\log\!\left(s_vD(q_a\mid x)+\frac{\xi}{R}\right),\qquad\ell_{A+B}(x)=\ell_A(x)+\ell_B(x)`)}
  <p>This retains both observed peak values and the Poisson count penalty. It does not force one-to-one peak assignments.
  The original Beta(6,2) and Gamma(2,1) enter this fixed-nuisance likelihood only through sᵥ = 0.75 and ξ = 2;
  those two identifiable quantities are calibrated directly.</p></li>
  <li><h4>Decode a 3D receiver position</h4><p>Build a 3D grid from the survey extent, padded by a selected fraction of survey spacing.
  Keep grid points within the selected support radius of a survey position. For MAP, retain the selected number of strongest
  grid locations and repeatedly halve the step, evaluating each location and its 26 neighbors, down to the selected final resolution.</p>
  ${eq(String.raw`\hat x_{\mathrm{MAP}}\approx\arg\max_{x\ \mathrm{in\ survey\ support}}\ell(x)`)}
  <p>The alternative posterior-median decoder assigns wⱼ ∝ exp(ℓ(xⱼ)/T) on the coarse grid and minimizes Σⱼwⱼ‖x−xⱼ‖.
  T is the calibrated posterior temperature. That alternative does not run MAP grid refinement.
  Empty fingerprints or ranges outside [0,R] return the survey centroid with an explicit fallback status, included in the reported errors.</p></li>
  </ol></section>`;
}
