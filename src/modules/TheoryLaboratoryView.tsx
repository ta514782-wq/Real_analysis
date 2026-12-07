import { useEffect, useMemo, useState } from 'react';
import { MathTex } from '../components/MathTex';
import { MetricCard } from '../components/MetricCard';
import { PlotlyChart } from '../components/PlotlyChart';

export type TheoryTopicId =
  | 'sequences'
  | 'epsdelta'
  | 'continuity'
  | 'gradients'
  | 'convexity'
  | 'taylor'
  | 'proofs';

const TOPICS: { id: TheoryTopicId; title: string }[] = [
  { id: 'sequences', title: '1. Sequences, Cauchy & Monotonicity' },
  { id: 'epsdelta', title: '2. Epsilon–Delta (ε–δ) Limit Lab' },
  { id: 'continuity', title: '3. Continuity, Kinks & Mean Value Theorem' },
  { id: 'gradients', title: '4. Gradients & Directional Derivatives' },
  { id: 'convexity', title: '5. Convexity & Global Optimality' },
  { id: 'taylor', title: "6. Taylor Polynomials & Remainder (k = 1..5)" },
  { id: 'proofs', title: '7. Step-by-Step Proof Laboratory' },
];

type EpsDeltaFnId = 'linear2x1' | 'quadratic' | 'jump' | 'removable';

interface EpsDeltaFnSpec {
  id: EpsDeltaFnId;
  label: string;
  formulaTex: string;
  defaultA: number;
  defaultL: number;
  evalFn: (x: number) => number;
  analyticalNote: string;
  quizQuestion: string;
  quizOptions: string[];
  quizCorrectIdx: number;
  quizExplanation: string;
}

const EPS_DELTA_FNS: EpsDeltaFnSpec[] = [
  {
    id: 'linear2x1',
    label: 'f(x) = 2x + 1 (Continuous)',
    formulaTex: 'f(x) = 2x + 1',
    defaultA: 1,
    defaultL: 3,
    evalFn: (x) => 2 * x + 1,
    analyticalNote: 'Since |f(x) - (2a+1)| = 2|x - a|, choosing δ = ε / 2 guarantees the limit holds everywhere.',
    quizQuestion: 'For f(x) = 2x + 1 and ε = 0.4, what is the largest δ guaranteed to keep |f(x) - 3| < ε near a = 1?',
    quizOptions: ['δ = 0.8', 'δ = 0.2', 'δ = 0.4'],
    quizCorrectIdx: 1,
    quizExplanation: '|(2x + 1) - 3| = 2|x - 1| < 0.4 ⟺ |x - 1| < 0.2, so δ = ε/2 = 0.2.',
  },
  {
    id: 'quadratic',
    label: 'f(x) = x² (Non-Uniform δ)',
    formulaTex: 'f(x) = x^2',
    defaultA: 2,
    defaultL: 4,
    evalFn: (x) => x * x,
    analyticalNote: 'Factor |x² - a²| = |x + a||x - a|. Bounding δ ≤ 1 makes |x + a| ≤ 2|a| + 1, so δ = min(1, ε/(2|a|+1)) suffices.',
    quizQuestion: 'Why does the required δ for f(x) = x² shrink as |a| grows?',
    quizOptions: [
      'Because x² is discontinuous at large |a|',
      'Because slope |f\'(a)| = 2|a| grows, amplifying deviations Δx',
      'Because ε depends on a',
    ],
    quizCorrectIdx: 1,
    quizExplanation: 'By MVT, Δy ≈ 2a Δx; steeper slope requires a tighter δ window to stay inside ±ε.',
  },
  {
    id: 'jump',
    label: 'Jump Step at a = 0 (Limit DNE)',
    formulaTex: 'f(x) = \\begin{cases} -1, & x < 0 \\\\ 1, & x \\ge 0 \\end{cases}',
    defaultA: 0,
    defaultL: 1,
    evalFn: (x) => (x < 0 ? -1 : 1),
    analyticalNote: 'Left limit (-1) ≠ right limit (+1). For ε ≤ 1, EVERY δ > 0 admits a counterexample x* ∈ (-δ, 0) violating |f(x*) - L| < ε.',
    quizQuestion: 'At a = 0 on this jump function, what happens for L = 1 and ε = 0.5?',
    quizOptions: [
      'No δ > 0 exists because every (-δ, 0) contains x* with |f(x*) - 1| = 2 ≥ 0.5',
      'Choosing δ = 0.25 makes the limit exist',
      'Only f(0) matters for limits',
    ],
    quizCorrectIdx: 0,
    quizExplanation: 'Limits depend on all punctured points 0 < |x - a| < δ; negative points stay at -1, violating L = 1 for any δ > 0.',
  },
  {
    id: 'removable',
    label: 'Removable Hole at a = 1 (f(1) = 3.5)',
    formulaTex: 'f(x) = \\begin{cases} x + 1, & x \\ne 1 \\\\ 3.5, & x = 1 \\end{cases}',
    defaultA: 1,
    defaultL: 2,
    evalFn: (x) => (Math.abs(x - 1) < 1e-9 ? 3.5 : x + 1),
    analyticalNote: 'Punctured condition 0 < |x - 1| < δ ignores x = 1! Hence lim_{x→1} f(x) = 2 holds with δ = ε even though f(1) = 3.5 ≠ 2.',
    quizQuestion: 'Why can lim_{x→1} f(x) = 2 hold even when f(1) = 3.5?',
    quizOptions: [
      'Because ε–δ inspects punctured neighborhoods 0 < |x - 1| < δ, excluding x = 1',
      'Because 3.5 rounds to 2 in IEEE-754',
      'It cannot hold; limit always equals f(1)',
    ],
    quizCorrectIdx: 0,
    quizExplanation: 'The condition 0 < |x - a| < δ deliberately excludes x = a; continuity additionally requires L = f(a).',
  },
];

interface ProofWalkthrough {
  id: string;
  title: string;
  assumptions: string;
  statementTex: string;
  steps: { title: string; tex: string; prose: string }[];
  question: string;
  options: string[];
  correctIdx: number;
  answerNote: string;
  conclusion: string;
}

const PROOF_WALKTHROUGHS: ProofWalkthrough[] = [
  {
    id: 'geom',
    title: '1. Geometric Sequence & Quadratic GD Convergence',
    assumptions: 'Let r ∈ ℝ satisfy |r| < 1 and x₀ ∈ ℝ. For GD on f(x) = x², r = 1 − 2α with 0 < α < 1.',
    statementTex: '\\lim_{n\\to\\infty} r^n x_0 = 0 \\quad (|r| < 1)',
    steps: [
      {
        title: 'Step 1 — Trivial Case',
        tex: 'r = 0 \\text{ or } x_0 = 0 \\implies |x_n - 0| = 0 < \\varepsilon\\; \\forall n \\ge 1.',
        prose: 'Handle r = 0 or x₀ = 0 first so subsequent logarithms are strictly defined.',
      },
      {
        title: 'Step 2 — Magnitude Equation',
        tex: '|x_n - 0| = |r|^n |x_0| < \\varepsilon \\iff |r|^n < \\frac{\\varepsilon}{|x_0|}',
        prose: 'Given any ε > 0, isolate the exponential decay factor |r|ⁿ.',
      },
      {
        title: 'Step 3 — Solve for Cutoff N(ε)',
        tex: '\\ln|r| < 0 \\implies n > \\frac{\\ln(\\varepsilon/|x_0|)}{\\ln|r|} \\implies N = \\max\\left(1, \\left\\lceil \\frac{\\ln(\\varepsilon/|x_0|)}{\\ln|r|} \\right\\rceil + 1\\right).',
        prose: 'Dividing by negative ln|r| reverses the inequality, yielding an explicit positive integer cutoff N.',
      },
    ],
    question: 'Why does dividing by ln|r| flip the inequality sign in Step 3?',
    options: [
      'Because 0 < |r| < 1 implies ln|r| < 0',
      'Because |x₀| may be negative',
      'Because ε is greater than 1',
    ],
    correctIdx: 0,
    answerNote: 'The natural logarithm is strictly negative on (0, 1), reversing < to > upon division.',
    conclusion: 'Thus ∀ε > 0, ∃N ∈ ℕ such that n ≥ N ⟹ |rⁿx₀ − 0| < ε, rigorously proving convergence.',
  },
  {
    id: 'cauchy',
    title: '2. Cauchy Criterion & Contractive Sequence Bound',
    assumptions: 'Suppose (xₙ) satisfies |xₙ₊₁ − xₙ| ≤ q|xₙ − xₙ₋₁| with constant q ∈ [0, 1).',
    statementTex: '\\forall \\varepsilon > 0,\\ \\exists N \\in \\mathbb{N}: m > n \\ge N \\implies |x_m - x_n| < \\varepsilon',
    steps: [
      {
        title: 'Step 1 — Induct Adjacent Steps',
        tex: '|x_{k+1} - x_k| \\le q^k |x_1 - x_0| \\quad \\forall k \\ge 0.',
        prose: 'Repeatedly apply the contraction inequality back to the initial step.',
      },
      {
        title: 'Step 2 — Triangle Inequality Across Long Tails (m > n)',
        tex: '|x_m - x_n| \\le \\sum_{k=n}^{m-1} |x_{k+1} - x_k| \\le |x_1 - x_0| \\sum_{k=n}^{m-1} q^k < \\frac{q^n}{1-q}|x_1 - x_0|.',
        prose: 'Unlike |xₙ₊₁ − xₙ| alone, the geometric series bounds ALL future pairs m > n simultaneously.',
      },
      {
        title: 'Step 3 — Completeness of ℝ',
        tex: '\\lim_{n\\to\\infty} \\frac{q^n}{1-q}|x_1 - x_0| = 0 \\implies (x_n)\\text{ is Cauchy } \\implies (x_n)\\text{ converges in }\\mathbb{R}.',
        prose: 'Note contrast: harmonic sums satisfy |sₙ₊₁ − sₙ| = 1/(n + 1) → 0 yet are NOT Cauchy!',
      },
    ],
    question: 'Does |xₙ₊₁ − xₙ| → 0 alone guarantee that (xₙ) converges?',
    options: [
      'Yes, always in ℝ',
      'No — harmonic partial sums Hₙ have 1/(n + 1) → 0 but diverge',
      'Only if x₀ > 0',
    ],
    correctIdx: 1,
    answerNote: 'Checking only consecutive differences misses slowly accumulating divergence like Σ 1/k.',
    conclusion: 'Geometric tail bounding proves Cauchyness and, by Completeness of ℝ, guarantees existence of a limit.',
  },
  {
    id: 'mct',
    title: '3. Monotone Convergence Theorem (Descent Sequences)',
    assumptions: 'Let f(xₙ) be monotone decreasing (f(xₙ₊₁) ≤ f(xₙ)) and bounded below by m_* ∈ ℝ.',
    statementTex: '\\exists L = \\inf_{n\\ge 0} f(x_n) \\in \\mathbb{R} \\text{ such that } \\lim_{n\\to\\infty} f(x_n) = L.',
    steps: [
      {
        title: 'Step 1 — Infimum Existence',
        tex: 'S = \\{f(x_n) : n \\ge 0\\} \\neq \\emptyset,\\ m_* \\le s\\; \\forall s \\in S \\implies L = \\inf S \\in \\mathbb{R}\\text{ exists}.',
        prose: 'By the Completeness Axiom of ℝ, every non-empty set bounded below has a greatest lower bound L.',
      },
      {
        title: 'Step 2 — ε-Characterization of Infimum',
        tex: '\\forall \\varepsilon > 0,\\ \\exists N \\in \\mathbb{N}: f(x_N) < L + \\varepsilon.',
        prose: 'Otherwise L + ε would be a strictly larger lower bound, contradicting the definition of infimum.',
      },
      {
        title: 'Step 3 — Monotonicity Traps the Tail',
        tex: 'n \\ge N \\implies L \\le f(x_n) \\le f(x_N) < L + \\varepsilon \\implies |f(x_n) - L| < \\varepsilon.',
        prose: 'Decreasing order keeps all subsequent values squeezed inside [L, L + ε).',
      },
    ],
    question: 'Does convergence of objective values f(xₙ) → L automatically imply iterates xₙ converge?',
    options: [
      'No — on flat valleys or symmetric minima, f(xₙ) can converge while xₙ oscillates or drifts to infinity',
      'Yes, always',
      'Only when L = 0',
    ],
    correctIdx: 0,
    answerNote: 'For example f(x) = e⁻ˣ decreases toward L = 0 while xₙ → +∞.',
    conclusion: 'Bounded monotone descent proves objective value convergence; coercivity or strong convexity is additionally needed for iterate convergence.',
  },
  {
    id: 'mvt',
    title: '4. Lagrange Mean Value Theorem (via Rolle’s Theorem)',
    assumptions: 'f is continuous on [a, b] and differentiable on (a, b), with a < b.',
    statementTex: '\\exists c \\in (a, b):\\ f\'(c) = \\frac{f(b) - f(a)}{b - a}',
    steps: [
      {
        title: 'Step 1 — Auxiliary Vertical Deviation Function',
        tex: 'g(x) = f(x) - \\left[f(a) + \\frac{f(b)-f(a)}{b-a}(x-a)\\right].',
        prose: 'Subtract the secant line from f(x) so endpoints match at height zero.',
      },
      {
        title: 'Step 2 — Verify Rolle Hypotheses',
        tex: 'g \\in C[a,b],\\ g\\text{ diff. on }(a,b),\\quad g(a) = 0,\\quad g(b) = 0.',
        prose: 'By Rolle’s theorem (proved via Extreme Value Theorem + Fermat interior extremum condition), g\'(c) = 0 for some c ∈ (a, b).',
      },
      {
        title: 'Step 3 — Differentiate g at Witness c',
        tex: '0 = g\'(c) = f\'(c) - \\frac{f(b)-f(a)}{b-a} \\implies f\'(c) = \\frac{f(b)-f(a)}{b-a}.',
        prose: 'Rearranging isolates the instantaneous slope f\'(c) equal to the average secant slope.',
      },
    ],
    question: 'Which assumption fails for f(x) = |x| on [-1, 1] when secant slope is 0 yet f\'(x) ∈ {-1, +1}?',
    options: [
      'Continuity on [-1, 1]',
      'Differentiability at x = 0 ∈ (-1, 1)',
      'Closedness of [-1, 1]',
    ],
    correctIdx: 1,
    answerNote: 'The corner at x = 0 violates differentiability on (a, b), breaking the MVT guarantee.',
    conclusion: 'MVT provides exact difference-to-derivative bridges used throughout Taylor bounds and Lipschitz estimates.',
  },
  {
    id: 'taylor',
    title: "5. Taylor's Theorem with Lagrange Remainder",
    assumptions: 'f ∈ Cᵏ[I] and f⁽ᵏ⁺¹⁾ exists on the open interval between x₀ and x.',
    statementTex: 'f(x) = T_k(x) + R_k(x),\\quad R_k(x) = \\frac{f^{(k+1)}(\\xi)}{(k+1)!}(x - x_0)^{k+1}',
    steps: [
      {
        title: 'Step 1 — Remainder Matching Constant M',
        tex: 'f(x) - T_k(x) = K(x - x_0)^{k+1},\\quad \\phi(t) = f(x) - T_k(t; x) - K(x-t)^{k+1}.',
        prose: 'Construct φ(t) on [x₀, x] such that φ(x₀) = φ(x) = 0.',
      },
      {
        title: 'Step 2 — Apply Rolle’s Theorem to φ(t)',
        tex: '\\exists \\xi \\text{ between } x_0\\text{ and } x:\\ 0 = \\phi\'(\\xi) = -\\frac{f^{(k+1)}(\\xi)}{k!}(x-\\xi)^k + (k+1)K(x-\\xi)^k.',
        prose: 'All intermediate polynomial terms telescope cleanly in φ\'(t), leaving only the (k + 1)-th derivative term.',
      },
      {
        title: 'Step 3 — Solve for K',
        tex: '\\xi \\neq x \\implies K = \\frac{f^{(k+1)}(\\xi)}{(k+1)!} \\implies |f(x) - T_k(x)| \\le \\frac{M_{k+1}}{(k+1)!}|x - x_0|^{k+1}.',
        prose: 'Bounding |f⁽ᵏ⁺¹⁾| ≤ Mₖ₊₁ produces an explicit worst-case global/local error envelope.',
      },
    ],
    question: 'Does matching Tₖ(x₀) values at one point prove Tₖ(x) → f(x) globally as k → ∞?',
    options: [
      'No — convergence requires Rₖ(x) → 0 (counterexample: e^(−1/x²) has Taylor series 0 at x = 0)',
      'Yes, for all C^∞ functions',
      'Only if f(0) = 0',
    ],
    correctIdx: 0,
    answerNote: 'Smooth C^∞ functions need not be analytic; analyticity requires Rₖ(x) → 0.',
    conclusion: 'Taylor’s Theorem bounds local truncation errors and underpins Newton & Gradient Descent step analysis.',
  },
  {
    id: 'descent',
    title: '6. Descent Lemma (L-Smooth Gradient Descent)',
    assumptions: 'f ∈ C¹(ℝⁿ) has L-Lipschitz gradient: ‖∇f(u) − ∇f(v)‖ ≤ L‖u − v‖ (for C², ‖H(x)‖₂ ≤ L).',
    statementTex: 'f\\bigl(X - \\alpha\\nabla f(X)\\bigr) \\le f(X) - \\alpha\\!\\left(1 - \\frac{L\\alpha}{2}\\right)\\|\\nabla f(X)\\|^2',
    steps: [
      {
        title: 'Step 1 — Fundamental Theorem Along Update Segment',
        tex: 'f(Y) - f(X) = \\int_0^1 \\nabla f\\bigl(X + t(Y-X)\\bigr)\\cdot (Y-X)\\,dt.',
        prose: 'Parameterize the step segment from X to Y = X − α∇f(X).',
      },
      {
        title: 'Step 2 — Add/Subtract ∇f(X) & Apply Lipschitz Bound',
        tex: 'f(Y) - f(X) \\le \\nabla f(X)\\cdot(Y-X) + L\\|Y-X\\|^2 \\int_0^1 t\\,dt = \\nabla f(X)\\cdot(Y-X) + \\frac{L}{2}\\|Y-X\\|^2.',
        prose: 'Cauchy–Schwarz + Lipschitz gradient yields the global quadratic upper surrogate.',
      },
      {
        title: 'Step 3 — Substitute Y − X = −α∇f(X)',
        tex: 'f(X_{n+1}) - f(X_n) \\le -\\alpha\\left(1 - \\frac{L\\alpha}{2}\\right)\\|\\nabla f(X_n)\\|^2 < 0\\quad \\forall\\, 0 < \\alpha < \\frac{2}{L}.',
        prose: 'Whenever 0 < α < 2/L and ∇f(Xₙ) ≠ 0, objective decrease is mathematically guaranteed.',
      },
    ],
    question: 'What step size maximizes the quadratic guarantee coefficient α(1 − Lα/2)?',
    options: ['α = 2/L', 'α = 1/L', 'α = 1/(2L)'],
    correctIdx: 1,
    answerNote: 'd/dα [α − Lα²/2] = 1 − Lα = 0 ⟹ α = 1/L gives guaranteed drop ≥ ‖∇f‖² / (2L).',
    conclusion: 'Global L-smoothness proves monotone descent for α ∈ (0, 2/L) and stability thresholds observed numerically in GradAI.',
  },
];

function factorial(n: number): number {
  let acc = 1;
  for (let i = 2; i <= n; i++) acc *= i;
  return acc;
}

export function TheoryLaboratoryView({
  initialTopic,
}: {
  initialTopic?: TheoryTopicId;
} = {}) {
  const [activeTopic, setActiveTopic] = useState<TheoryTopicId>(initialTopic ?? 'sequences');

  useEffect(() => {
    if (initialTopic) {
      setActiveTopic(initialTopic);
    }
  }, [initialTopic]);

  // 1. Sequences & Contraction
  const [seqAlpha, setSeqAlpha] = useState(0.15);
  const [seqX0, setSeqX0] = useState(8);
  const [seqEps, setSeqEps] = useState(0.05);

  // 2. Epsilon-Delta Visualizer
  const [edFnId, setEdFnId] = useState<EpsDeltaFnId>('linear2x1');
  const [edA, setEdA] = useState(1.0);
  const [edL, setEdL] = useState(3.0);
  const [edEps, setEdEps] = useState(0.5);
  const [edDelta, setEdDelta] = useState(0.2);
  const [edQuizChoice, setEdQuizChoice] = useState<number | null>(null);

  // 3. Continuity / Kink & MVT
  const [kinkAlpha, setKinkAlpha] = useState(0.6);
  const [mvtA, setMvtA] = useState(0.0);
  const [mvtB, setMvtB] = useState(2.0);

  // 6. Configurable Taylor Laboratory
  const [taylorX0, setTaylorX0] = useState(1.0);
  const [taylorDegree, setTaylorDegree] = useState<1 | 2 | 3 | 4 | 5>(3);
  const [taylorHalfWidth, setTaylorHalfWidth] = useState(2.5);

  // 7. Proof Lab state
  const [activeProofId, setActiveProofId] = useState('geom');
  const [revealedSteps, setRevealedSteps] = useState(1);
  const [proofQuizChoice, setProofQuizChoice] = useState<number | null>(null);

  const activeEdSpec = EPS_DELTA_FNS.find((f) => f.id === edFnId) ?? EPS_DELTA_FNS[0];
  const activeProof =
    PROOF_WALKTHROUGHS.find((p) => p.id === activeProofId) ?? PROOF_WALKTHROUGHS[0];

  const sequenceDemo = useMemo(() => {
    const r = 1 - 2 * seqAlpha;
    const nSteps = 30;
    const xs: number[] = [];
    const ys: number[] = [];
    let firstNWithinEps: number | null = null;
    for (let n = 0; n <= nSteps; n++) {
      const val = Math.pow(r, n) * seqX0;
      xs.push(n);
      ys.push(val);
      if (firstNWithinEps === null && Math.abs(val) < seqEps) {
        firstNWithinEps = n;
      }
    }
    let analyticalN: number | null = null;
    if (Math.abs(seqX0) < seqEps) {
      analyticalN = 0;
    } else if (r === 0) {
      analyticalN = 1;
    } else if (Math.abs(r) > 0 && Math.abs(r) < 1) {
      analyticalN = Math.max(0, Math.ceil(Math.log(seqEps / Math.abs(seqX0)) / Math.log(Math.abs(r))));
    }
    const lastGap = Math.abs((ys[ys.length - 1] ?? 0) - (ys[ys.length - 2] ?? 0));
    const isBounded = Math.abs(r) <= 1 || seqX0 === 0;
    const isMonotone = seqX0 === 0 || (r >= 0 && r <= 1) || r > 1;
    return { r, xs, ys, firstNWithinEps, analyticalN, lastGap, isBounded, isMonotone };
  }, [seqAlpha, seqX0, seqEps]);

  const epsDeltaResult = useMemo(() => {
    const viewSpan = Math.max(2.0, edDelta * 1.8);
    const xMin = edA - viewSpan;
    const xMax = edA + viewSpan;
    const xs: number[] = [];
    const ys: number[] = [];
    for (let i = 0; i <= 220; i++) {
      const x = xMin + (i / 220) * (xMax - xMin);
      xs.push(x);
      ys.push(activeEdSpec.evalFn(x));
    }

    // Check punctured δ-neighborhood (a - δ, a + δ) \ {a} for witness counterexamples
    let witnessX: number | null = null;
    let witnessY: number | null = null;
    let maxDevInDelta = 0;
    const checkSamples = 200;
    for (let i = 1; i < checkSamples; i++) {
      const offset = -edDelta + (i / checkSamples) * (2 * edDelta);
      if (Math.abs(offset) < 1e-6) continue;
      const xCand = edA + offset;
      const yCand = activeEdSpec.evalFn(xCand);
      const dev = Math.abs(yCand - edL);
      if (dev > maxDevInDelta) maxDevInDelta = dev;
      if (dev >= edEps && witnessX === null) {
        witnessX = xCand;
        witnessY = yCand;
      }
    }

    const yAll = [...ys, edL - edEps, edL + edEps];
    const yLo = Math.min(...yAll) - 0.6;
    const yHi = Math.max(...yAll) + 0.6;

    return {
      xs,
      ys,
      xMin,
      xMax,
      yLo,
      yHi,
      witnessX,
      witnessY,
      maxDevInDelta,
      holdsOnSample: witnessX === null,
    };
  }, [activeEdSpec, edA, edL, edEps, edDelta]);

  const kinkDemo = useMemo(() => {
    const xs: number[] = [];
    const ys: number[] = [];
    let x = 0.5;
    for (let n = 0; n <= 20; n++) {
      xs.push(n);
      ys.push(x);
      const grad = x > 0 ? 1 : x < 0 ? -1 : 0;
      x = x - kinkAlpha * grad;
    }
    return { xs, ys };
  }, [kinkAlpha]);

  const mvtDemo = useMemo(() => {
    const a = Math.min(mvtA, mvtB - 0.25);
    const b = Math.max(mvtB, a + 0.25);
    const f = (x: number) => x * x * x - 3 * x;
    const fp = (x: number) => 3 * x * x - 3;
    const fa = f(a);
    const fb = f(b);
    const secantSlope = (fb - fa) / (b - a);
    const cSq = (a * a + a * b + b * b) / 3;
    const cPos = Math.sqrt(Math.max(0, cSq));
    const cNeg = -cPos;
    const c =
      cPos > a && cPos < b
        ? cPos
        : cNeg > a && cNeg < b
        ? cNeg
        : 0.5 * (a + b);
    const fc = f(c);
    const tanSlope = fp(c);

    const pad = 0.35;
    const xs: number[] = [];
    const ys: number[] = [];
    for (let i = 0; i <= 120; i++) {
      const xv = a - pad + (i / 120) * (b - a + 2 * pad);
      xs.push(xv);
      ys.push(f(xv));
    }

    const tanSpan = Math.min(0.9, (b - a) * 0.45);
    const tanXs = [c - tanSpan, c + tanSpan];
    const tanYs = [fc - tanSlope * tanSpan, fc + tanSlope * tanSpan];

    return { a, b, fa, fb, c, fc, secantSlope, tanSlope, xs, ys, tanXs, tanYs };
  }, [mvtA, mvtB]);

  const taylorData = useMemo(() => {
    // f(x) = sin(x) + 0.2*x^2
    const f = (x: number) => Math.sin(x) + 0.2 * x * x;
    const derivsAt = (x0: number): number[] => [
      Math.sin(x0) + 0.2 * x0 * x0,
      Math.cos(x0) + 0.4 * x0,
      -Math.sin(x0) + 0.4,
      -Math.cos(x0),
      Math.sin(x0),
      Math.cos(x0),
    ];
    const d = derivsAt(taylorX0);
    // Analytical upper bound on |f^(k+1)(xi)| over any real interval
    const nextDerivBound = taylorDegree === 1 ? 1.4 : 1.0;

    const xs: number[] = [];
    const yExact: number[] = [];
    const yTk: number[] = [];
    const yErr: number[] = [];
    const yBound: number[] = [];

    let observedMaxError = 0;
    let maxLagrangeBound = 0;
    const xStart = taylorX0 - taylorHalfWidth;
    const xEnd = taylorX0 + taylorHalfWidth;

    for (let i = 0; i <= 180; i++) {
      const x = xStart + (i / 180) * (xEnd - xStart);
      const dx = x - taylorX0;
      let poly = 0;
      for (let m = 0; m <= taylorDegree; m++) {
        poly += (d[m] / factorial(m)) * Math.pow(dx, m);
      }
      const exact = f(x);
      const err = Math.abs(exact - poly);
      const bound =
        (nextDerivBound / factorial(taylorDegree + 1)) * Math.pow(Math.abs(dx), taylorDegree + 1);
      observedMaxError = Math.max(observedMaxError, err);
      maxLagrangeBound = Math.max(maxLagrangeBound, bound);
      xs.push(x);
      yExact.push(exact);
      yTk.push(poly);
      yErr.push(err);
      yBound.push(bound);
    }

    return {
      xs,
      yExact,
      yTk,
      yErr,
      yBound,
      f0: d[0],
      observedMaxError,
      maxLagrangeBound,
      nextDerivBound,
    };
  }, [taylorX0, taylorDegree, taylorHalfWidth]);

  return (
    <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
      {/* Left Topic Index */}
      <div className="space-y-4 xl:col-span-4">
        <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#0F141D]">
          <h2 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
            Real Analysis Theory Laboratory
          </h2>
          <p className="mt-1 text-xs text-slate-600 dark:text-slate-400">
            Formal MATH 303 foundations connecting sequences, ε–δ limits, Cauchy criteria, MVT, proofs, convexity, and Taylor remainders to optimization.
          </p>

          <div className="mt-4 space-y-1.5">
            {TOPICS.map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setActiveTopic(t.id)}
                className={`min-h-[40px] w-full rounded-md border px-3 py-2 text-left text-xs font-medium transition-colors ${
                  activeTopic === t.id
                    ? 'border-cyan-500/60 bg-cyan-50 text-cyan-800 dark:bg-cyan-500/12 dark:text-cyan-300'
                    : 'border-slate-200 bg-slate-50 text-slate-700 hover:border-slate-300 hover:text-slate-900 dark:border-slate-800 dark:bg-[#0B0F17] dark:text-slate-300 dark:hover:border-slate-700 dark:hover:text-slate-100'
                }`}
              >
                {t.title}
              </button>
            ))}
          </div>
        </div>

        <div className="space-y-2.5 rounded-lg border border-slate-200 bg-white p-5 text-xs leading-relaxed text-slate-700 dark:border-slate-800 dark:bg-[#0F141D] dark:text-slate-300">
          <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
            Numerical Evidence vs. Mathematical Proof
          </h3>
          <p>
            In Real Analysis, a <span className="font-medium text-cyan-700 dark:text-cyan-300">mathematical proof</span> deduces a universal statement for all <span className="font-mono">n ∈ ℕ</span> or all <span className="font-mono">x ∈ D</span> from axioms and verified hypotheses (e.g., completeness of ℝ, L-smoothness, convexity).
          </p>
          <p className="text-slate-600 dark:text-slate-400">
            Finite interactive plots and IEEE-754 sampling provide <span className="font-medium text-amber-700 dark:text-amber-300">numerical evidence</span> and counterexample detection—not analytic proofs. Even if 200 grid points satisfy <span className="font-mono">|f(x) − L| &lt; ε</span>, proving a limit holds universally requires algebraic inequalities.
          </p>
        </div>
      </div>

      {/* Right Interactive Theory Stage */}
      <div className="space-y-5 xl:col-span-8">
        {activeTopic === 'sequences' && (
          <div className="space-y-5">
            <div className="space-y-4 rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#0F141D]">
              <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
                1. Sequences, Limits, Cauchy Criterion, Boundedness &amp; Monotonicity
              </h3>
              <p className="text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                Gradient Descent generates an infinite sequence <span className="font-mono">(xₙ)</span>. Real Analysis classifies its asymptotic behavior using four foundational concepts:
              </p>

              <div className="grid grid-cols-1 gap-3 text-xs leading-relaxed md:grid-cols-2">
                <div className="space-y-1.5 rounded border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-[#0B0F17]">
                  <div className="font-semibold text-cyan-700 dark:text-cyan-300">ε–N Limit &amp; Divergence</div>
                  <MathTex block tex="\lim_{n\to\infty} x_n = L \iff \forall \varepsilon > 0,\ \exists N \in \mathbb{N}: n \ge N \implies |x_n - L| < \varepsilon" />
                  <p className="text-slate-600 dark:text-slate-400">
                    If no real limit <span className="font-mono">L</span> satisfies this, <span className="font-mono">(xₙ)</span> diverges—either unboundedly (<span className="font-mono">|xₙ| → ∞</span>) or by bounded oscillation (e.g. <span className="font-mono">(−1)ⁿ</span>).
                  </p>
                </div>

                <div className="space-y-1.5 rounded border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-[#0B0F17]">
                  <div className="font-semibold text-emerald-700 dark:text-emerald-300">Cauchy Sequence Criterion</div>
                  <MathTex block tex="\forall \varepsilon > 0,\ \exists N \in \mathbb{N}: m, n \ge N \implies |x_m - x_n| < \varepsilon" />
                  <p className="text-slate-600 dark:text-slate-400">
                    By Completeness of ℝ, a sequence converges in ℝ iff it is Cauchy. Checking consecutive gaps <span className="font-mono">|xₙ₊₁ − xₙ|</span> alone is only numerical evidence—only an analytic tail bound for all <span className="font-mono">m &gt; n</span> proves Cauchyness.
                  </p>
                </div>

                <div className="space-y-1.5 rounded border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-[#0B0F17]">
                  <div className="font-semibold text-amber-700 dark:text-amber-300">Boundedness &amp; Monotonicity</div>
                  <MathTex block tex="\text{Monotone Convergence: } (x_n \text{ monotone}) \land (\exists M: |x_n| \le M) \implies (x_n) \text{ converges}" />
                  <p className="text-slate-600 dark:text-slate-400">
                    Monotone increasing bounded above converges to <span className="font-mono">sup {'{xₙ}'}</span>; monotone decreasing bounded below converges to <span className="font-mono">inf {'{xₙ}'}</span>. On <span className="font-mono">f(x) = x²</span>, <span className="font-mono">0 &lt; α ≤ 0.5</span> gives monotone convergence.
                  </p>
                </div>

                <div className="space-y-1.5 rounded border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-[#0B0F17]">
                  <div className="font-semibold text-slate-900 dark:text-slate-100">Worked Example (Exact Cutoff)</div>
                  <MathTex block tex="x_n = (1-2\alpha)^n x_0,\quad \alpha=0.1,\ x_0=10 \implies x_n = (0.8)^n \cdot 10" />
                  <p className="text-slate-600 dark:text-slate-400">
                    For <span className="font-mono">ε = 0.05</span>: <span className="font-mono">10·(0.8)ⁿ &lt; 0.05 ⟺ n &gt; ln(0.005)/ln(0.8) ≈ 23.74</span>, so <span className="font-mono">N = 24</span> proves convergence analytically.
                  </p>
                </div>
              </div>

              <div className="grid grid-cols-1 gap-3 pt-1 sm:grid-cols-3">
                <div>
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-700 dark:text-slate-300">Learning Rate α</span>
                    <span className="font-mono text-cyan-700 dark:text-cyan-300">{seqAlpha.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.02}
                    max={1.15}
                    step={0.01}
                    value={seqAlpha}
                    onChange={(e) => setSeqAlpha(Number(e.target.value))}
                    className="mt-1.5 w-full accent-cyan-500"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-700 dark:text-slate-300">Initial x₀</span>
                    <span className="font-mono text-cyan-700 dark:text-cyan-300">{seqX0}</span>
                  </div>
                  <input
                    type="range"
                    min={-10}
                    max={10}
                    step={1}
                    value={seqX0}
                    onChange={(e) => setSeqX0(Number(e.target.value))}
                    className="mt-1.5 w-full accent-cyan-500"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-700 dark:text-slate-300">ε-Band Radius</span>
                    <span className="font-mono text-amber-700 dark:text-amber-300">{seqEps}</span>
                  </div>
                  <input
                    type="range"
                    min={0.01}
                    max={1.0}
                    step={0.01}
                    value={seqEps}
                    onChange={(e) => setSeqEps(Number(e.target.value))}
                    className="mt-1.5 w-full accent-amber-500"
                  />
                </div>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <MetricCard
                label="Contraction Ratio r = 1 - 2α"
                value={sequenceDemo.r.toFixed(3)}
                detail={Math.abs(sequenceDemo.r) < 1 ? '|r| < 1 (Contractive Cauchy)' : '|r| ≥ 1 (Non-Contractive)'}
                tone={Math.abs(sequenceDemo.r) < 1 ? 'emerald' : 'rose'}
              />
              <MetricCard
                label="Formal Cutoff N(ε)"
                value={
                  sequenceDemo.analyticalN !== null
                    ? String(sequenceDemo.analyticalN)
                    : '∞ (Diverges)'
                }
                detail={`Analytical N for |xₙ − 0| < ${seqEps}`}
                tone="cyan"
              />
              <MetricCard
                label="Bounded & Monotone"
                value={sequenceDemo.isBounded ? 'Bounded' : 'Unbounded'}
                detail={
                  sequenceDemo.isMonotone
                    ? 'Monotone sequence'
                    : 'Alternating sign (non-monotone)'
                }
                tone={sequenceDemo.isBounded ? 'emerald' : 'rose'}
              />
              <MetricCard
                label="Adjacent Step |x₃₀ - x₂₉|"
                value={sequenceDemo.lastGap.toExponential(2)}
                detail={
                  Math.abs(sequenceDemo.r) < 1
                    ? sequenceDemo.r < 0
                      ? 'Oscillating → 0'
                      : 'Monotone → 0'
                    : Math.abs(sequenceDemo.r) === 1
                    ? 'Bounded cycle (not Cauchy)'
                    : 'Diverges'
                }
                tone={Math.abs(sequenceDemo.r) < 1 ? 'emerald' : 'amber'}
              />
            </div>

            <PlotlyChart
              data={[
                {
                  x: sequenceDemo.xs,
                  y: sequenceDemo.ys,
                  type: 'scatter',
                  mode: 'lines+markers',
                  name: 'Iterate xₙ',
                  line: { color: '#06B6D4', width: 2 },
                },
                {
                  x: [0, 30],
                  y: [seqEps, seqEps],
                  type: 'scatter',
                  mode: 'lines',
                  name: '+ε bound',
                  line: { color: '#F59E0B', width: 1.2, dash: 'dot' },
                },
                {
                  x: [0, 30],
                  y: [-seqEps, -seqEps],
                  type: 'scatter',
                  mode: 'lines',
                  name: '-ε bound',
                  line: { color: '#F59E0B', width: 1.2, dash: 'dot' },
                },
              ]}
              layout={{
                title: {
                  text: 'Interactive ε–N Sequence Convergence Tube',
                  font: { size: 13, color: '#E2E8F0' },
                },
                xaxis: { title: { text: 'Index n' } },
                yaxis: { title: { text: 'xₙ' } },
              }}
              height={340}
            />
          </div>
        )}

        {activeTopic === 'epsdelta' && (
          <div className="space-y-5">
            <div className="space-y-4 rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#0F141D]">
              <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
                2. Interactive Epsilon–Delta (ε–δ) Limit Visualizer
              </h3>
              <MathTex block tex="\lim_{x \to a} f(x) = L \iff \forall \varepsilon > 0,\ \exists \delta > 0:\ 0 < |x - a| < \delta \implies |f(x) - L| < \varepsilon" />

              <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                {EPS_DELTA_FNS.map((fn) => (
                  <button
                    key={fn.id}
                    type="button"
                    onClick={() => {
                      setEdFnId(fn.id);
                      setEdA(fn.defaultA);
                      setEdL(fn.defaultL);
                      setEdEps(0.5);
                      setEdDelta(0.2);
                      setEdQuizChoice(null);
                    }}
                    className={`min-h-[38px] rounded border px-3 py-2 text-left font-mono text-xs transition-colors ${
                      edFnId === fn.id
                        ? 'border-cyan-500/60 bg-cyan-50 text-cyan-800 dark:bg-cyan-500/12 dark:text-cyan-300'
                        : 'border-slate-200 bg-slate-50 text-slate-700 hover:border-slate-300 dark:border-slate-800 dark:bg-[#0B0F17] dark:text-slate-300 dark:hover:border-slate-700'
                    }`}
                  >
                    {fn.label}
                  </button>
                ))}
              </div>

              <div className="rounded border border-slate-200 bg-slate-50 p-3 text-xs text-slate-700 dark:border-slate-800 dark:bg-[#0B0F17] dark:text-slate-300">
                <MathTex block tex={activeEdSpec.formulaTex} />
                <p className="text-slate-600 dark:text-slate-400">{activeEdSpec.analyticalNote}</p>
              </div>

              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <div>
                  <label htmlFor="ed-a" className="block text-xs text-slate-700 dark:text-slate-300">
                    Point a
                  </label>
                  <input
                    id="ed-a"
                    type="number"
                    step="0.25"
                    value={edA}
                    onChange={(e) => setEdA(Number(e.target.value) || 0)}
                    className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                  />
                </div>
                <div>
                  <label htmlFor="ed-l" className="block text-xs text-slate-700 dark:text-slate-300">
                    Proposed Limit L
                  </label>
                  <input
                    id="ed-l"
                    type="number"
                    step="0.25"
                    value={edL}
                    onChange={(e) => setEdL(Number(e.target.value) || 0)}
                    className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-[#07090E] dark:text-slate-100"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-xs">
                    <span className="text-amber-700 dark:text-amber-300">ε</span>
                    <span className="font-mono text-amber-700 dark:text-amber-300">{edEps.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.1}
                    max={2.0}
                    step={0.05}
                    value={edEps}
                    onChange={(e) => setEdEps(Number(e.target.value))}
                    className="mt-2 w-full accent-amber-500"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-xs">
                    <span className="text-cyan-700 dark:text-cyan-300">δ</span>
                    <span className="font-mono text-cyan-700 dark:text-cyan-300">{edDelta.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.05}
                    max={1.5}
                    step={0.05}
                    value={edDelta}
                    onChange={(e) => setEdDelta(Number(e.target.value))}
                    className="mt-2 w-full accent-cyan-500"
                  />
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <MetricCard
                label="Sampled Punctured Grid Check"
                value={epsDeltaResult.holdsOnSample ? '● Satisfied on Grid' : '✖ Violated'}
                detail={
                  epsDeltaResult.holdsOnSample
                    ? 'All 200 sampled points inside ε-band (numerical evidence only)'
                    : `Counterexample x* = ${epsDeltaResult.witnessX!.toFixed(3)}`
                }
                tone={epsDeltaResult.holdsOnSample ? 'emerald' : 'rose'}
              />
              <MetricCard
                label="Max |f(x) - L| on (a-δ, a+δ)\\{a}"
                value={epsDeltaResult.maxDevInDelta.toFixed(4)}
                detail={`Target threshold ε = ${edEps.toFixed(2)}`}
                tone={epsDeltaResult.maxDevInDelta < edEps ? 'cyan' : 'rose'}
              />
              <MetricCard
                label="Counterexample Witness"
                value={
                  epsDeltaResult.witnessX !== null
                    ? `x* = ${epsDeltaResult.witnessX.toFixed(3)}`
                    : 'None on grid'
                }
                detail={
                  epsDeltaResult.witnessY !== null
                    ? `f(x*) = ${epsDeltaResult.witnessY.toFixed(3)}`
                    : 'Shrink δ or check algebraically'
                }
                tone={epsDeltaResult.witnessX !== null ? 'rose' : 'default'}
              />
            </div>

            <PlotlyChart
              data={[
                {
                  x: epsDeltaResult.xs,
                  y: epsDeltaResult.ys,
                  type: 'scatter',
                  mode: 'lines',
                  name: 'f(x)',
                  line: { color: '#38BDF8', width: 2.3 },
                },
                {
                  x: [epsDeltaResult.xMin, epsDeltaResult.xMax],
                  y: [edL + edEps, edL + edEps],
                  type: 'scatter',
                  mode: 'lines',
                  name: 'L + ε',
                  line: { color: '#F59E0B', width: 1.4, dash: 'dash' },
                },
                {
                  x: [epsDeltaResult.xMin, epsDeltaResult.xMax],
                  y: [edL - edEps, edL - edEps],
                  type: 'scatter',
                  mode: 'lines',
                  name: 'L - ε',
                  line: { color: '#F59E0B', width: 1.4, dash: 'dash' },
                },
                {
                  x: [edA - edDelta, edA - edDelta],
                  y: [epsDeltaResult.yLo, epsDeltaResult.yHi],
                  type: 'scatter',
                  mode: 'lines',
                  name: 'a - δ',
                  line: { color: '#10B981', width: 1.3, dash: 'dot' },
                },
                {
                  x: [edA + edDelta, edA + edDelta],
                  y: [epsDeltaResult.yLo, epsDeltaResult.yHi],
                  type: 'scatter',
                  mode: 'lines',
                  name: 'a + δ',
                  line: { color: '#10B981', width: 1.3, dash: 'dot' },
                },
                {
                  x: [edA],
                  y: [edL],
                  type: 'scatter',
                  mode: 'markers',
                  name: `Proposed (a=${edA}, L=${edL})`,
                  marker: { size: 9, color: '#0284C7', line: { color: '#0F172A', width: 1.5 } },
                },
                ...(epsDeltaResult.witnessX !== null && epsDeltaResult.witnessY !== null
                  ? [
                      {
                        x: [epsDeltaResult.witnessX],
                        y: [epsDeltaResult.witnessY],
                        type: 'scatter' as const,
                        mode: 'markers' as const,
                        name: 'Witness Violation x*',
                        marker: { size: 11, color: '#F43F5E', symbol: 'x' as const },
                      },
                    ]
                  : []),
              ]}
              layout={{
                title: {
                  text: `ε–δ Neighborhood Box around (a = ${edA}, L = ${edL})`,
                  font: { size: 13, color: '#E2E8F0' },
                },
                xaxis: { title: { text: 'x' } },
                yaxis: { title: { text: 'f(x)' }, range: [epsDeltaResult.yLo, epsDeltaResult.yHi] },
              }}
              height={360}
            />

            {/* Mini Conceptual Check */}
            <div className="space-y-2.5 rounded-lg border border-slate-200 bg-white p-4 text-xs dark:border-slate-800 dark:bg-[#0F141D]">
              <div className="font-semibold text-slate-900 dark:text-slate-100">
                Conceptual Check: {activeEdSpec.quizQuestion}
              </div>
              <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-3">
                {activeEdSpec.quizOptions.map((opt, idx) => (
                  <button
                    key={opt}
                    type="button"
                    onClick={() => setEdQuizChoice(idx)}
                    className={`min-h-[38px] rounded border px-3 py-2 text-left transition-colors ${
                      edQuizChoice === idx
                        ? idx === activeEdSpec.quizCorrectIdx
                          ? 'border-emerald-500/60 bg-emerald-50 text-emerald-900 dark:bg-emerald-950/30 dark:text-emerald-200'
                          : 'border-rose-500/60 bg-rose-50 text-rose-900 dark:bg-rose-950/30 dark:text-rose-200'
                        : 'border-slate-200 bg-slate-50 text-slate-700 hover:border-slate-300 dark:border-slate-800 dark:bg-[#0B0F17] dark:text-slate-300 dark:hover:border-slate-700'
                    }`}
                  >
                    {opt}
                  </button>
                ))}
              </div>
              {edQuizChoice !== null && (
                <div
                  className={
                    edQuizChoice === activeEdSpec.quizCorrectIdx
                      ? 'text-emerald-700 dark:text-emerald-300'
                      : 'text-rose-700 dark:text-rose-300'
                  }
                >
                  {edQuizChoice === activeEdSpec.quizCorrectIdx ? '● Correct: ' : '✖ Not quite: '}
                  {activeEdSpec.quizExplanation}
                </div>
              )}
            </div>
          </div>
        )}

        {activeTopic === 'continuity' && (
          <div className="space-y-5">
            <div className="space-y-4 rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#0F141D]">
              <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
                3. Continuity, Differentiability &amp; The Mean Value Theorem (MVT)
              </h3>
              <div className="grid grid-cols-1 gap-3 text-xs leading-relaxed md:grid-cols-2">
                <div className="space-y-1.5 rounded border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-[#0B0F17]">
                  <div className="font-semibold text-cyan-700 dark:text-cyan-300">Continuity vs Differentiability</div>
                  <MathTex block tex="\text{Differentiable at } c \implies \text{Continuous at } c \quad (\text{converse fails!})" />
                  <p className="text-slate-600 dark:text-slate-400">
                    Counterexample: <span className="font-mono">f(x) = |x|</span> is continuous and convex on ℝ, yet has no derivative at <span className="font-mono">x = 0</span>. Because <span className="font-mono">|f&apos;(x)| = 1</span> never vanishes, constant-step GD oscillates endlessly around 0.
                  </p>
                </div>

                <div className="space-y-1.5 rounded border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-[#0B0F17]">
                  <div className="font-semibold text-emerald-700 dark:text-emerald-300">Mean Value Theorem (Lagrange)</div>
                  <MathTex block tex="f \in C[a,b] \text{ diff. on } (a,b) \implies \exists c \in (a,b):\ f'(c) = \frac{f(b)-f(a)}{b-a}" />
                  <p className="text-slate-600 dark:text-slate-400">
                    Worked example on <span className="font-mono">f(x) = x³ − 3x</span> over <span className="font-mono">[0, 2]</span>: secant slope is <span className="font-mono">1</span>, and <span className="font-mono">f&apos;(c) = 3c² − 3 = 1 ⟹ c = 2/√3 ≈ 1.1547 ∈ (0, 2)</span>.
                  </p>
                </div>
              </div>

              <div className="grid grid-cols-1 gap-4 pt-1 md:grid-cols-2">
                <div>
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-700 dark:text-slate-300">MVT Interval Start a</span>
                    <span className="font-mono text-cyan-700 dark:text-cyan-300">a = {mvtA.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={-2.0}
                    max={1.0}
                    step={0.1}
                    value={mvtA}
                    onChange={(e) => setMvtA(Number(e.target.value))}
                    className="mt-1.5 w-full accent-cyan-500"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-700 dark:text-slate-300">MVT Interval End b</span>
                    <span className="font-mono text-cyan-700 dark:text-cyan-300">b = {mvtB.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={-0.5}
                    max={2.4}
                    step={0.1}
                    value={mvtB}
                    onChange={(e) => setMvtB(Number(e.target.value))}
                    className="mt-1.5 w-full accent-cyan-500"
                  />
                </div>
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                <MetricCard
                  label="Secant Slope"
                  value={mvtDemo.secantSlope.toFixed(4)}
                  detail={`On [${mvtDemo.a.toFixed(2)}, ${mvtDemo.b.toFixed(2)}]`}
                  tone="amber"
                />
                <MetricCard
                  label="Witness Point c ∈ (a, b)"
                  value={mvtDemo.c.toFixed(4)}
                  detail={`f'(c) = ${mvtDemo.tanSlope.toFixed(4)}`}
                  tone="emerald"
                />
                <MetricCard
                  label="Verification |f'(c) - Secant|"
                  value={Math.abs(mvtDemo.tanSlope - mvtDemo.secantSlope).toExponential(2)}
                  detail="Exact MVT tangent match"
                  tone="cyan"
                />
              </div>
            </div>

            <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
              <PlotlyChart
                data={[
                  {
                    x: mvtDemo.xs,
                    y: mvtDemo.ys,
                    type: 'scatter',
                    mode: 'lines',
                    name: 'f(x) = x³ - 3x',
                    line: { color: '#38BDF8', width: 2.3 },
                  },
                  {
                    x: [mvtDemo.a, mvtDemo.b],
                    y: [mvtDemo.fa, mvtDemo.fb],
                    type: 'scatter',
                    mode: 'lines+markers',
                    name: 'Secant [a, b]',
                    line: { color: '#F59E0B', width: 2, dash: 'dash' },
                    marker: { size: 7, color: '#F59E0B' },
                  },
                  {
                    x: mvtDemo.tanXs,
                    y: mvtDemo.tanYs,
                    type: 'scatter',
                    mode: 'lines',
                    name: `Tangent at c=${mvtDemo.c.toFixed(2)}`,
                    line: { color: '#10B981', width: 2.5 },
                  },
                  {
                    x: [mvtDemo.c],
                    y: [mvtDemo.fc],
                    type: 'scatter',
                    mode: 'markers',
                    name: 'MVT Point (c, f(c))',
                    marker: { size: 9, color: '#F43F5E', line: { color: '#0F172A', width: 1.5 } },
                  },
                ]}
                layout={{
                  title: {
                    text: 'Mean Value Theorem: Parallel Secant & Tangent',
                    font: { size: 13, color: '#E2E8F0' },
                  },
                  xaxis: { title: { text: 'x' } },
                  yaxis: { title: { text: 'f(x)' } },
                }}
                height={340}
              />

              <div className="space-y-3">
                <div className="space-y-2 rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-[#0F141D]">
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-700 dark:text-slate-300">Kink Counterexample f(x) = |x| Step α</span>
                    <span className="font-mono text-amber-700 dark:text-amber-300">α = {kinkAlpha.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.1}
                    max={1.2}
                    step={0.05}
                    value={kinkAlpha}
                    onChange={(e) => setKinkAlpha(Number(e.target.value))}
                    className="w-full accent-amber-500"
                  />
                </div>
                <PlotlyChart
                  data={[
                    {
                      x: kinkDemo.xs,
                      y: kinkDemo.ys,
                      type: 'scatter',
                      mode: 'lines+markers',
                      name: 'xₙ on f(x) = |x|',
                      line: { color: '#F59E0B', width: 2 },
                    },
                  ]}
                  layout={{
                    title: {
                      text: 'Non-Differentiable Kink Oscillation on f(x) = |x|',
                      font: { size: 13, color: '#E2E8F0' },
                    },
                    xaxis: { title: { text: 'Iteration n' } },
                    yaxis: { title: { text: 'xₙ' } },
                  }}
                  height={265}
                />
              </div>
            </div>
          </div>
        )}

        {activeTopic === 'gradients' && (
          <div className="space-y-4 rounded-lg border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-[#0F141D]">
            <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
              4. Partial Derivatives, Gradients &amp; Steepest Descent Proof
            </h3>
            <p className="text-xs leading-relaxed text-slate-700 dark:text-slate-300">
              For a differentiable function <span className="font-mono">f : ℝⁿ → ℝ</span> and unit direction vector <span className="font-mono">u</span> (<span className="font-mono">‖u‖ = 1</span>), the directional derivative measures the instantaneous rate of change along <span className="font-mono">u</span>:
            </p>
            <div className="rounded border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-[#0B0F17]">
              <MathTex block tex="D_u f(X) = \lim_{t \to 0} \frac{f(X + tu) - f(X)}{t} = \nabla f(X) \cdot u = \|\nabla f(X)\|\,\|u\|\,\cos\theta" />
            </div>
            <p className="text-xs leading-relaxed text-slate-700 dark:text-slate-300">
              By the Cauchy–Schwarz inequality, <span className="font-mono">-‖∇f(X)‖ ≤ D_u f(X) ≤ ‖∇f(X)‖</span>. The minimum (steepest descent) occurs uniquely when <span className="font-mono">cos θ = -1</span>:
            </p>
            <div className="rounded border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-[#0B0F17]">
              <MathTex block tex="u^* = -\frac{\nabla f(X)}{\|\nabla f(X)\|} \implies X_{n+1} = X_n - \alpha \nabla f(X_n)" />
            </div>
            <div className="space-y-1.5 rounded border border-slate-200 bg-slate-50 p-4 text-xs leading-relaxed text-slate-700 dark:border-slate-800 dark:bg-[#0B0F17] dark:text-slate-300">
              <div className="font-semibold text-cyan-700 dark:text-cyan-300">Worked Example &amp; Geometric Limitation:</div>
              <p>
                On <span className="font-mono">f(x, y) = x² + 10y²</span> at <span className="font-mono">(5, 2)</span>, <span className="font-mono">∇f(5, 2) = (10, 40)</span>. The steepest descent vector points 4× more strongly in <span className="font-mono">-y</span> than <span className="font-mono">-x</span>, causing zig-zagging across narrow canyons unless step sizes respect <span className="font-mono">α &lt; 2/λ_{'{max}'} = 2/20 = 0.1</span> or Momentum/Adam smooth the path.
              </p>
            </div>
          </div>
        )}

        {activeTopic === 'convexity' && (
          <div className="space-y-4 rounded-lg border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-[#0F141D]">
            <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
              5. Convexity, Second-Order Conditions &amp; Global Guarantees
            </h3>
            <p className="text-xs leading-relaxed text-slate-700 dark:text-slate-300">
              A function <span className="font-mono">f : ℝⁿ → ℝ</span> on a convex set is convex iff for all <span className="font-mono">x, y</span> and <span className="font-mono">t ∈ [0, 1]</span>:
            </p>
            <div className="rounded border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-[#0B0F17]">
              <MathTex block tex="f(tx + (1-t)y) \le t f(x) + (1-t) f(y)" />
            </div>
            <p className="text-xs leading-relaxed text-slate-700 dark:text-slate-300">
              If <span className="font-mono">f ∈ C²</span>, convexity holds iff its Hessian matrix is positive semidefinite everywhere:
            </p>
            <div className="rounded border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-[#0B0F17]">
              <MathTex block tex="H(X) = \nabla^2 f(X) \succeq 0 \iff \lambda_i(H(X)) \ge 0 \;\; \forall i" />
            </div>
            <div className="space-y-2 rounded border border-slate-200 bg-slate-50 p-4 text-xs leading-relaxed text-slate-700 dark:border-slate-800 dark:bg-[#0B0F17] dark:text-slate-300">
              <div className="font-semibold text-emerald-700 dark:text-emerald-400">
                ● Mathematical Guarantee (Convex Case):
              </div>
              <p>
                Every stationary point (<span className="font-mono">∇f(X*) = 0</span>) of a convex function is automatically a global minimum. If <span className="font-mono">f</span> is <span className="font-mono">μ</span>-strongly convex and <span className="font-mono">L</span>-smooth, Gradient Descent with <span className="font-mono">0 &lt; α &lt; 2/L</span> converges linearly globally.
              </p>
              <div className="pt-1 font-semibold text-amber-700 dark:text-amber-400">
                ▲ Higher-Order &amp; Non-Convex Caveats:
              </div>
              <p>
                1) When <span className="font-mono">f&apos;&apos;(x*) = 0</span> in 1D (or <span className="font-mono">det H = 0</span> in 2D), second derivatives are inconclusive: <span className="font-mono">x⁴</span> has a strict minimum at 0 whereas <span className="font-mono">x³</span> has an inflection point.
                2) Sampling <span className="font-mono">λ_min(H) ≥ 0</span> on a finite box <span className="font-mono">[-R, R]²</span> is only numerical evidence—proving convexity requires verifying <span className="font-mono">H(X) ⪰ 0</span> algebraically on the entire domain.
              </p>
            </div>
          </div>
        )}

        {activeTopic === 'taylor' && (
          <div className="space-y-5">
            <div className="space-y-4 rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#0F141D]">
              <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
                6. Taylor Polynomial Laboratory (Degree k = 1..5) &amp; Lagrange Remainder
              </h3>
              <p className="text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                For <span className="font-mono">f(x) = sin(x) + 0.2x² ∈ C^∞(ℝ)</span>, the <span className="font-mono">k</span>-th Taylor polynomial <span className="font-mono">T_k(x)</span> around <span className="font-mono">x₀</span> matches derivatives through order <span className="font-mono">k</span>, with remainder bounded via <span className="font-mono">|R_k(x)| ≤ M_{'{k+1}'} |x − x₀|^(k+1) / (k+1)!</span>.
              </p>
              <div className="rounded border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-[#0B0F17]">
                <MathTex block tex="T_k(x) = \sum_{m=0}^{k} \frac{f^{(m)}(x_0)}{m!}(x - x_0)^m,\qquad |f(x) - T_k(x)| \le \frac{\sup_{\xi}|f^{(k+1)}(\xi)|}{(k+1)!}|x - x_0|^{k+1}" />
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                <div>
                  <div className="mb-1.5 text-xs text-slate-700 dark:text-slate-300">Polynomial Degree k</div>
                  <div className="flex gap-1.5">
                    {([1, 2, 3, 4, 5] as const).map((deg) => (
                      <button
                        key={deg}
                        type="button"
                        onClick={() => setTaylorDegree(deg)}
                        className={`min-h-[36px] flex-1 rounded border py-1.5 font-mono text-xs transition-colors ${
                          taylorDegree === deg
                            ? 'border-cyan-500/70 bg-cyan-50 text-cyan-800 dark:bg-cyan-500/15 dark:text-cyan-200'
                            : 'border-slate-200 bg-slate-50 text-slate-700 hover:border-slate-300 dark:border-slate-800 dark:bg-[#0B0F17] dark:text-slate-300 dark:hover:border-slate-700'
                        }`}
                      >
                        k={deg}
                      </button>
                    ))}
                  </div>
                </div>
                <div>
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-700 dark:text-slate-300">Expansion Point x₀</span>
                    <span className="font-mono text-cyan-700 dark:text-cyan-300">{taylorX0.toFixed(1)}</span>
                  </div>
                  <input
                    type="range"
                    min={-2.0}
                    max={2.5}
                    step={0.1}
                    value={taylorX0}
                    onChange={(e) => setTaylorX0(Number(e.target.value))}
                    className="mt-2 w-full accent-cyan-500"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-700 dark:text-slate-300">Interval Radius r</span>
                    <span className="font-mono text-amber-700 dark:text-amber-300">±{taylorHalfWidth.toFixed(1)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.5}
                    max={3.5}
                    step={0.25}
                    value={taylorHalfWidth}
                    onChange={(e) => setTaylorHalfWidth(Number(e.target.value))}
                    className="mt-2 w-full accent-amber-500"
                  />
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <MetricCard
                label={`Max Observed |f - T_${taylorDegree}|`}
                value={taylorData.observedMaxError.toExponential(3)}
                detail={`Over [x₀ - ${taylorHalfWidth}, x₀ + ${taylorHalfWidth}]`}
                tone="cyan"
              />
              <MetricCard
                label="Lagrange Remainder Bound"
                value={taylorData.maxLagrangeBound.toExponential(3)}
                detail={`M_${taylorDegree + 1} = ${taylorData.nextDerivBound.toFixed(1)}`}
                tone="emerald"
              />
              <MetricCard
                label="Bound Verification"
                value={
                  taylorData.observedMaxError <= taylorData.maxLagrangeBound + 1e-12
                    ? '● Observed ≤ Bound'
                    : '▲ Exceeds Bound'
                }
                detail="Assumes f ∈ C^(k+1)"
                tone="emerald"
              />
            </div>

            <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
              <PlotlyChart
                data={[
                  {
                    x: taylorData.xs,
                    y: taylorData.yExact,
                    type: 'scatter',
                    mode: 'lines',
                    name: 'Exact f(x)',
                    line: { color: '#38BDF8', width: 2.5 },
                  },
                  {
                    x: taylorData.xs,
                    y: taylorData.yTk,
                    type: 'scatter',
                    mode: 'lines',
                    name: `Taylor T_${taylorDegree}(x)`,
                    line: { color: '#10B981', width: 2, dash: 'dash' },
                  },
                  {
                    x: [taylorX0],
                    y: [taylorData.f0],
                    type: 'scatter',
                    mode: 'markers',
                    name: `x₀ = ${taylorX0.toFixed(1)}`,
                    marker: { size: 9, color: '#F43F5E', line: { color: '#0F172A', width: 1.5 } },
                  },
                ]}
                layout={{
                  title: {
                    text: `f(x) vs T_${taylorDegree}(x) around x₀ = ${taylorX0.toFixed(1)}`,
                    font: { size: 13, color: '#E2E8F0' },
                  },
                  xaxis: { title: { text: 'x' } },
                  yaxis: { title: { text: 'y' } },
                }}
                height={340}
              />

              <PlotlyChart
                data={[
                  {
                    x: taylorData.xs,
                    y: taylorData.yErr.map((v) => Math.max(v, 1e-16)),
                    type: 'scatter',
                    mode: 'lines',
                    name: `Observed |f(x) - T_${taylorDegree}(x)|`,
                    line: { color: '#F59E0B', width: 2 },
                  },
                  {
                    x: taylorData.xs,
                    y: taylorData.yBound.map((v) => Math.max(v, 1e-16)),
                    type: 'scatter',
                    mode: 'lines',
                    name: 'Lagrange Bound',
                    line: { color: '#10B981', width: 1.8, dash: 'dot' },
                  },
                ]}
                layout={{
                  title: {
                    text: 'Approximation Error vs Lagrange Remainder Envelope',
                    font: { size: 13, color: '#E2E8F0' },
                  },
                  xaxis: { title: { text: 'x' } },
                  yaxis: { title: { text: 'Error Magnitude' }, type: 'log' },
                }}
                height={340}
              />
            </div>
          </div>
        )}

        {activeTopic === 'proofs' && (
          <div className="space-y-5">
            <div className="space-y-4 rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#0F141D]">
              <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
                7. Step-by-Step Real Analysis Proof Laboratory
              </h3>
              <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
                {PROOF_WALKTHROUGHS.map((pw) => (
                  <button
                    key={pw.id}
                    type="button"
                    onClick={() => {
                      setActiveProofId(pw.id);
                      setRevealedSteps(1);
                      setProofQuizChoice(null);
                    }}
                    className={`min-h-[40px] rounded border px-3 py-2 text-left text-xs font-medium transition-colors ${
                      activeProofId === pw.id
                        ? 'border-cyan-500/60 bg-cyan-50 text-cyan-800 dark:bg-cyan-500/12 dark:text-cyan-300'
                        : 'border-slate-200 bg-slate-50 text-slate-700 hover:border-slate-300 dark:border-slate-800 dark:bg-[#0B0F17] dark:text-slate-300 dark:hover:border-slate-700'
                    }`}
                  >
                    {pw.title}
                  </button>
                ))}
              </div>
            </div>

            <div className="space-y-4 rounded-lg border border-slate-200 bg-white p-5 text-xs dark:border-slate-800 dark:bg-[#0F141D]">
              <div className="space-y-1">
                <div className="font-semibold text-amber-700 dark:text-amber-300">Hypotheses / Assumptions</div>
                <p className="text-slate-700 dark:text-slate-300">{activeProof.assumptions}</p>
              </div>

              <div className="rounded border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-[#0B0F17]">
                <div className="mb-1 font-semibold text-cyan-700 dark:text-cyan-300">Theorem Statement</div>
                <MathTex block tex={activeProof.statementTex} />
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-mono text-slate-600 dark:text-slate-400">
                  Showing {revealedSteps} of {activeProof.steps.length} proof steps
                </span>
                <div className="flex gap-2">
                  <button
                    type="button"
                    onClick={() =>
                      setRevealedSteps((s) => Math.min(activeProof.steps.length, s + 1))
                    }
                    disabled={revealedSteps >= activeProof.steps.length}
                    className="min-h-[36px] rounded bg-cyan-600 px-3 py-1.5 font-semibold text-white hover:bg-cyan-500 disabled:opacity-40 dark:bg-cyan-500 dark:text-slate-950 dark:hover:bg-cyan-400"
                  >
                    Reveal Next Step
                  </button>
                  <button
                    type="button"
                    onClick={() => setRevealedSteps(activeProof.steps.length)}
                    className="min-h-[36px] rounded border border-slate-300 bg-slate-50 px-3 py-1.5 text-slate-700 hover:border-slate-400 dark:border-slate-700 dark:bg-[#0B0F17] dark:text-slate-200 dark:hover:border-slate-500"
                  >
                    Reveal All
                  </button>
                  <button
                    type="button"
                    onClick={() => setRevealedSteps(1)}
                    className="min-h-[36px] rounded border border-slate-300 bg-slate-50 px-3 py-1.5 text-slate-600 hover:text-slate-900 dark:border-slate-700 dark:bg-[#0B0F17] dark:text-slate-400 dark:hover:text-slate-200"
                  >
                    Reset
                  </button>
                </div>
              </div>

              <div className="space-y-3">
                {activeProof.steps.slice(0, revealedSteps).map((step) => (
                  <div
                    key={step.title}
                    className="space-y-1.5 rounded border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-[#0B0F17]"
                  >
                    <div className="font-semibold text-emerald-700 dark:text-emerald-300">{step.title}</div>
                    <MathTex block tex={step.tex} />
                    <p className="text-slate-600 dark:text-slate-400">{step.prose}</p>
                  </div>
                ))}
              </div>

              {revealedSteps >= activeProof.steps.length && (
                <div className="rounded border border-emerald-500/35 bg-emerald-50 p-3 text-emerald-900 dark:bg-emerald-950/20 dark:text-emerald-200">
                  <span className="font-semibold">● Q.E.D. Conclusion: </span>
                  {activeProof.conclusion}
                </div>
              )}

              <div className="space-y-2 rounded border border-slate-200 bg-slate-50 p-4 dark:border-slate-800 dark:bg-[#0B0F17]">
                <div className="font-semibold text-slate-900 dark:text-slate-100">
                  Proof Check: {activeProof.question}
                </div>
                <div className="grid grid-cols-1 gap-1.5">
                  {activeProof.options.map((opt, idx) => (
                    <button
                      key={opt}
                      type="button"
                      onClick={() => setProofQuizChoice(idx)}
                      className={`min-h-[38px] rounded border px-3 py-2 text-left transition-colors ${
                        proofQuizChoice === idx
                          ? idx === activeProof.correctIdx
                            ? 'border-emerald-500/60 bg-emerald-50 text-emerald-900 dark:bg-emerald-950/30 dark:text-emerald-200'
                            : 'border-rose-500/60 bg-rose-50 text-rose-900 dark:bg-rose-950/30 dark:text-rose-200'
                          : 'border-slate-200 bg-white text-slate-700 hover:border-slate-300 dark:border-slate-800 dark:bg-[#0F141D] dark:text-slate-300 dark:hover:border-slate-700'
                      }`}
                    >
                      {opt}
                    </button>
                  ))}
                </div>
                {proofQuizChoice !== null && (
                  <div
                    className={
                      proofQuizChoice === activeProof.correctIdx
                        ? 'text-emerald-700 dark:text-emerald-300'
                        : 'text-rose-700 dark:text-rose-300'
                    }
                  >
                    {proofQuizChoice === activeProof.correctIdx ? '● Verified: ' : '✖ Review: '}
                    {activeProof.answerNote}
                  </div>
                )}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
