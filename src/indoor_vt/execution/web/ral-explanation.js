import katex from '/vendor/katex/katex.mjs';

const math = tex => katex.renderToString(tex, {displayMode: true, throwOnError: true,
  strict: 'error', trust: false, output: 'htmlAndMathml'});
const eq = tex => `<div class="finisher-equation">${math(tex)}</div>`;

export function rangeBaselineExplanation(method, receipt) {
  const full = method.registered_kind === 'full';
  const introduction = `<p>VTs come from the frozen MPUrge-star + shared-image likelihood finisher. The reference fingerprints and VT map come from the empty room at the query noise level, using independent noise draws. Only query fingerprints see obstacles. Source coordinates stay fixed during localisation.</p>
    <p>Let x be the unknown 3D receiver coordinate, v꜀ₖ reconstructed VT k for AP c, and r꜀ₐ measured query peak a in metres. Its predicted range is d꜀ₖ(x)=‖x−v꜀ₖ‖. Each assignment M꜀ uses each peak and VT at most once, separately for each AP.</p>`;
  const fullMethod = `<h3>1. Initialise with the saved MPUrge-MAP</h3>
    <p>Use the same calibrated reference-fingerprint matcher and weighted-neighbour position x₀ as the original SMART-LEA control.</p>
    <h3>2. Match ranges at the current position</h3>
    ${eq(String.raw`M_{t,c}=\arg\min_{M_c:\,|M_c|=\min(n_c,K_c)}\sum_{(a,k)\in M_c}(r_{ca}-\|x_t-v_{ck}\|)^2`)}
    <p>n꜀ is the number of measured peaks and K꜀ the number of supplied VTs. Hungarian matching minimises squared range differences while matching as many pairs as possible. There is no rejection penalty, pattern window, probability model or peak unification in this refinement matcher. If set sizes differ, excess elements remain unmatched.</p>
    <h3>3. Update the receiver position with those pairs fixed</h3>
    ${eq(String.raw`x_{t+1}=\arg\min_x\sum_c\sum_{(a,k)\in M_{t,c}}(\|x-v_{ck}\|-r_{ca})^2`)}
    <p>The existing Multilateration3D least-squares solver starts at xₜ. Repeat matching and updating four times, as in the saved calibrated SMART-LEA control. Insufficient 3D geometry or a failed update returns the original x₀. There is no displacement penalty or separate joint position-search stage.</p>`;
  const scale = receipt?.parameters?.ral?.effective_scale_m;
  const constantMethod = `<h3>1. Evaluate the original RAL assignment objective</h3>
    ${eq(String.raw`E(x)=\sum_c\min_{M_c}\left[\sum_{(a,k)\in M_c}\frac{(r_{ca}-\|x-v_{ck}\|)^2}{s^2}+g^2(n_c-|M_c|)\right]`)}
    <p>s is one effective residual scale selected on calibration and fixed for both APs and every evaluation condition${Number.isFinite(scale) ? `: <strong>${scale.toFixed(6)} m</strong>` : ''}. n꜀ is the number of measured query peaks for AP c, and g is the inherited unmatched-peak gate. An unmatched observation costs g²; unused VTs cost zero. Sorted-range dynamic programming computes the minimum partial assignment. This is the original minimum-assignment objective; it does not sum over assignments or integrate over noise.</p>
    <h3>2. Evaluate a fixed grid and decode position</h3>
    ${eq(String.raw`w(x)\propto q(x)\exp\left[-E(x)/(2T)-h(x_z-\mu_z)^2/(2s_z^2)\right],\qquad\widehat x=\arg\min_y\sum_{x\in G}w(x)\|y-x\|`)}
    <p>G uses a fixed 5 cm horizontal spacing and nine height nodes. Horizontal support comes from survey coordinates; the height support and quadrature weights q(x) come from empty-room calibration heights. T is the inherited temperature. μz and sz² are calibration-height mean and variance; the selected extra height weight h is zero. The decoder returns the weighted geometric median.</p>
    <p>Visibility α is zero. No survey-noise estimate or injected query σ enters this localizer. The constant replaces the entire effective scale, not just σ inside the old multiplier/floor formula. The original viewer uses an adaptive grid; this saved ablation uses the fixed grid recorded above.</p>`;
  return introduction + (full ? fullMethod : constantMethod) +
    `<details><summary>Shared VT supplier: generator and finisher formulas</summary>${starRALExplanation({registered_kind:'vt'})}</details>`;
}

export function starRALExplanation(method) {
  const kind = method.registered_kind;
  const source = `<h3>1. Generate local MPUrge-star hypotheses</h3>
    <ol><li>Form nearest-receiver neighbourhoods. Apply the standard MPUrge pair matcher independently within each AP.</li>
    <li>For each central peak, take its directly matched peaks within that neighbourhood. Each star supplies at most one peak per receiver; it does not take a transitive connected component.</li>
    <li>For a star T, estimate its candidate coordinate v from measured ranges rᵢₐ at known survey coordinates xᵢ:</li></ol>
    ${eq(String.raw`\widehat v_T=\arg\min_v\sum_{(i,a)\in T}(\|v-x_i\|-r_{ia})^2`)}
    <p>Multilateration requires at least four receivers and full 3D rank. Retain all valid star candidates; no candidate clustering or relative-support filter is inserted before this finisher.</p>
    <h3>2. Select and move sources under one likelihood objective</h3>
    <p>Variables are each AP’s source coordinates V and source-detection probabilities π. A partial matching M uses each observed peak and source at most once at each receiver. Let φₛ(e) be the zero-mean Gaussian density with standard deviation s, b the uniform background range intensity, and θₖ=log(πₖ/(1−πₖ)). The matching partition is</p>
    ${eq(String.raw`Z_i(V,\theta)=\sum_{M}\prod_{(a,k)\in M}\frac{e^{\theta_k}\,\phi_s(r_{ia}-\|v_k-x_i\|)}{b}`)}
    <p>The implementation uses a Bethe approximation Z̃ᵢ to that sum. With N survey receivers, K sources and Mᵣ measured peaks, its per-AP objective is</p>
    ${eq(String.raw`J_a=N\sum_k\log(1+e^{\theta_k})-\sum_i\log\widetilde Z_i+\sum_k R_\kappa(\theta_k)+\lambda\log(M_r+1)K`)}
    ${eq(String.raw`R_\kappa(\theta)=\kappa[2\log(1+e^\theta)-\theta]+\log B(1+\kappa,1+\kappa)`)}
    <p>R is the negative log Beta prior on π, including its normalising constant. λ and κ are calibrated. The two AP maps additionally favour compatible image-source separations:</p>
    ${eq(String.raw`J=J_A+J_B+\beta\min_L\left[\sum_{(k,l)\in L}\frac{(\|v_{Ak}-v_{Bl}\|-\widehat d)^2}{\tau^2}+K_A+K_B-2|L|\right]`)}
    <p>L pairs source hypotheses, not measured peaks. d̂ is the separation between two first-return source estimates obtained from the survey. τ and β use the frozen calibrated rule. Observation assignments and reconstruction metrics remain separate within each AP.</p>
    <ol><li>Start with an empty source set.</li><li>Propose source additions from the star pool, optimise coordinates and π, and accept only a decrease of the same J.</li><li>Consider deletions and the calibrated bounded number of pair replacements under that same J. Stop when no admissible move improves it.</li></ol>
    <p>The range scale comes from robust first-return residuals and the calibrated floor; no test noise label, true VT count, wall geometry or obstacle boundary is an input. This approximate discrete/continuous search does not guarantee a global minimum.</p>`;
  if (kind === 'vt') return source;
  const ral = `<h3>3. Range-Assignment Localisation — visibility α = 0</h3>
    <p>For a possible receiver coordinate x, qₐ is an observed query range and dₖ(x)=‖x−vₖ‖ is a range predicted by the reconstructed map. Match separately within each AP. Unmatched predicted sources have no penalty; each unmatched observed peak costs g²:</p>
    ${eq(String.raw`E(x)=\sum_{c\in\{A,B\}}\min_{M_c}\left[\sum_{(a,k)\in M_c}\frac{(q_{ca}-\|x-v_{ck}\|)^2}{s_c^2}+g^2(n_c-|M_c|)\right]`)}
    ${eq(String.raw`s_c=\sqrt{(m\widehat\sigma_c)^2+f^2},\qquad \alpha_{\mathrm{visibility}}=0`)}
    <p>n꜀ is the observed peak count, g the unmatched-peak gate, m the calibrated noise multiplier, f the calibrated residual floor, and σ̂꜀ the noise estimated from the empty reference survey. There is no learned source-visibility preference in RAL and no source π forwarded from the finisher.</p>
    <p>Sorted squared range distances have a non-crossing minimum-cost assignment, so dynamic programming computes this minimum without a general Hungarian solve. This registered RAL variant uses the minimum, not a sum over assignments.</p>
    ${eq(String.raw`w(x)\propto q(x)\exp\!\left[-\frac{E(x)}{2T}-h\frac{(x_z-\mu_z)^2}{2s_z^2}\right]`)}
    <p>q(x) is the grid’s quadrature weight, T is temperature and h is the calibrated height weight. μz and sz² come only from labelled empty-room calibration heights. Grid support comes from survey coordinates, not room walls. The selected decoder returns either Σw(x)x/Σw(x), or the geometric median minimising Σw(x)‖y−x‖ over y. This is numerical grid integration; its recorded resolution is calibrated once.</p>`;
  const map = `<h3>3. MPUrge-MAP initializer</h3><p>Compare the query to each empty-room reference fingerprint using the calibrated MPUrge-MAP matcher. Average matched dissimilarities and divide by matched coverage. Select the k references with the smallest dissimilarity Dⱼ and return their weighted mean:</p>
    ${eq(String.raw`\widehat x_0=\frac{\sum_{j\in N_k}D_j^{-\gamma}x_j}{\sum_{j\in N_k}D_j^{-\gamma}}`)}
    <p>The initializer uses measured reference fingerprints; it does not use the source map. In calibration, an exactly coincident reference position is excluded. k, γ and matcher parameters are selected across the same mixed-noise calibration table.</p>`;
  const lea = `<h3>4. SMART-LEA receiver refinement</h3><p>At xₜ, predict the ranges to the frozen VT map and apply the selected MPUrge matcher separately for A and B. Keep those assignments Mₜ fixed while updating the receiver position:</p>
    ${eq(String.raw`x_{t+1}=\arg\min_x\sum_{c}\sum_{(a,k)\in M_{t,c}}(\|x-v_{ck}\|-q_{ca})^2`)}
    <p>Repeat the calibrated number of iterations. The source coordinates stay frozen. A failed update returns the original initializer. SMART-LEA’s α is its range-versus-pattern weight, a different parameter from the RAL visibility α fixed at zero.</p>`;
  return source + (kind.startsWith('ral') ? ral : map) + (kind.endsWith('lea') ? lea : '');
}
