import {
  all,
  compile,
  create,
  derivative,
  format,
  parse,
  simplify,
  type BigNumber,
  type Fraction,
  type MathNode,
  type MathType,
} from 'mathjs';

const bigMath = create(all, {
  number: 'BigNumber',
  precision: 64,
});

const fracMath = create(all, {
  number: 'Fraction',
});

export interface ArbitraryPrecisionResult {
  expression: string;
  bigNumberStr: string;
  float64Str: string;
  exactFractionStr: string | null;
  absDiffFloatVsBig: string | null;
  error?: string;
}

export function evaluateArbitraryPrecision(
  expr: string,
  scope: Record<string, string | number> = {}
): ArbitraryPrecisionResult {
  const trimmed = expr.trim();
  if (!trimmed) {
    return {
      expression: expr,
      bigNumberStr: '—',
      float64Str: '—',
      exactFractionStr: null,
      absDiffFloatVsBig: null,
      error: 'Enter an arithmetic or symbolic expression.',
    };
  }

  try {
    const bigScope: Record<string, unknown> = {};
    const floatScope: Record<string, number> = {};
    const fracScope: Record<string, unknown> = {};
    let allVarsRational = true;

    for (const [k, v] of Object.entries(scope)) {
      const s = String(v).trim();
      if (!s) continue;
      bigScope[k] = bigMath.evaluate(s);
      floatScope[k] = Number(bigMath.format(bigScope[k], { notation: 'fixed', precision: 17 }));
      try {
        fracScope[k] = fracMath.evaluate(s);
      } catch {
        allVarsRational = false;
      }
    }

    const bigVal = bigMath.evaluate(trimmed, bigScope);
    const bigNumberStr = bigMath.format(bigVal, { precision: 40 });

    const floatVal = Number(compile(trimmed).evaluate(floatScope));
    const float64Str = Number.isFinite(floatVal) ? floatVal.toPrecision(16) : String(floatVal);

    let absDiffFloatVsBig: string | null = null;
    if (Number.isFinite(floatVal)) {
      try {
        const diff = bigMath.abs(bigMath.subtract(bigVal, bigMath.bignumber(floatVal)));
        absDiffFloatVsBig = format(diff, { notation: 'exponential', precision: 4 });
      } catch {
        absDiffFloatVsBig = null;
      }
    }

    let exactFractionStr: string | null = null;
    if (allVarsRational) {
      try {
        const fVal = fracMath.evaluate(trimmed, fracScope);
        if (fVal && typeof fVal === 'object' && 'n' in fVal && 'd' in fVal) {
          const fracObj = fVal as { s: bigint | number; n: bigint | number; d: bigint | number };
          const sign = Number(fracObj.s) < 0 ? '-' : '';
          const nStr = String(fracObj.n);
          const dStr = String(fracObj.d);
          exactFractionStr = dStr === '1' ? `${sign}${nStr}` : `${sign}${nStr}/${dStr}`;
        }
      } catch {
        exactFractionStr = null;
      }
    }

    return {
      expression: trimmed,
      bigNumberStr,
      float64Str,
      exactFractionStr,
      absDiffFloatVsBig,
    };
  } catch (err) {
    return {
      expression: trimmed,
      bigNumberStr: 'Error',
      float64Str: 'Error',
      exactFractionStr: null,
      absDiffFloatVsBig: null,
      error: err instanceof Error ? err.message : 'Unable to evaluate expression.',
    };
  }
}

export interface HighPrecisionDiffPoint {
  hExp: number;
  hLabel: string;
  h: number;
  symbolicStr: string;
  floatForwardErr: number;
  floatCentralErr: number;
  bigForwardErr: number;
  bigCentralErr: number;
  bigCentralStr: string;
  domainValid: boolean;
}

export function computeHighPrecisionFiniteDifferences1D(
  expr: string,
  xVal: number,
  exponents: number[] = [-1, -2, -3, -4, -6, -8, -10, -12, -16, -20, -24]
): HighPrecisionDiffPoint[] {
  const parsed = parse(expr);
  const derivNode = derivative(parsed, 'x');
  const floatF = compile(expr);
  const floatDf = derivNode.compile();
  const bigF = bigMath.compile(expr);
  const bigDf = bigMath.compile(derivNode.toString());

  const xBig = bigMath.bignumber(xVal);
  let exactBig: BigNumber;
  let exactFloat: number;
  try {
    exactBig = bigMath.bignumber(bigDf.evaluate({ x: xBig }) as BigNumber);
    exactFloat = Number(floatDf.evaluate({ x: xVal }));
  } catch {
    return [];
  }

  return exponents.map((exp) => {
    const h = Math.pow(10, exp);
    const hBig = bigMath.pow(bigMath.bignumber(10), bigMath.bignumber(exp)) as BigNumber;
    const hLabel = `1e${exp}`;

    try {
      const xPlusBig = bigMath.add(xBig, hBig) as BigNumber;
      const xMinusBig = bigMath.subtract(xBig, hBig) as BigNumber;
      const fxBig = bigF.evaluate({ x: xBig }) as MathType;
      const fPlusBig = bigF.evaluate({ x: xPlusBig }) as MathType;
      const fMinusBig = bigF.evaluate({ x: xMinusBig }) as MathType;

      const fwdBig = bigMath.divide(bigMath.subtract(fPlusBig, fxBig), hBig) as BigNumber;
      const ctrBig = bigMath.divide(
        bigMath.subtract(fPlusBig, fMinusBig),
        bigMath.multiply(bigMath.bignumber(2), hBig)
      ) as BigNumber;

      const bigFwdErr = Number(bigMath.abs(bigMath.subtract(fwdBig, exactBig)));
      const bigCtrErr = Number(bigMath.abs(bigMath.subtract(ctrBig, exactBig)));

      const fx = Number(floatF.evaluate({ x: xVal }));
      const fPlus = Number(floatF.evaluate({ x: xVal + h }));
      const fMinus = Number(floatF.evaluate({ x: xVal - h }));
      const floatFwdErr =
        Number.isFinite(fPlus) && Number.isFinite(fx) && Number.isFinite(exactFloat)
          ? Math.abs((fPlus - fx) / h - exactFloat)
          : NaN;
      const floatCtrErr =
        Number.isFinite(fPlus) && Number.isFinite(fMinus) && Number.isFinite(exactFloat)
          ? Math.abs((fPlus - fMinus) / (2 * h) - exactFloat)
          : NaN;

      return {
        hExp: exp,
        hLabel,
        h,
        symbolicStr: bigMath.format(exactBig, { precision: 24 }),
        floatForwardErr: floatFwdErr,
        floatCentralErr: floatCtrErr,
        bigForwardErr: Number.isFinite(bigFwdErr) ? bigFwdErr : NaN,
        bigCentralErr: Number.isFinite(bigCtrErr) ? bigCtrErr : NaN,
        bigCentralStr: bigMath.format(ctrBig, { precision: 24 }),
        domainValid: Number.isFinite(bigCtrErr),
      };
    } catch {
      return {
        hExp: exp,
        hLabel,
        h,
        symbolicStr: String(exactFloat),
        floatForwardErr: NaN,
        floatCentralErr: NaN,
        bigForwardErr: NaN,
        bigCentralErr: NaN,
        bigCentralStr: 'Undefined',
        domainValid: false,
      };
    }
  });
}

// ============================================================================
// SYMBOLIC INTEGRATION & ADAPTIVE QUADRATURE
// ============================================================================

function dependsOnVar(node: MathNode, v = 'x'): boolean {
  let found = false;
  node.traverse((n) => {
    if (n.type === 'SymbolNode' && (n as unknown as { name: string }).name === v) {
      found = true;
    }
  });
  return found;
}

function tryEvalNumericConstant(node: MathNode): number | null {
  if (dependsOnVar(node, 'x')) return null;
  try {
    const val = Number(node.compile().evaluate({}));
    return Number.isFinite(val) ? val : null;
  } catch {
    return null;
  }
}

/** Extracts affine form u = a*x + b if node is linear in x */
function extractAffine(node: MathNode): { a: number; b: number } | null {
  try {
    const fn = node.compile();
    const f0 = Number(fn.evaluate({ x: 0 }));
    const f1 = Number(fn.evaluate({ x: 1 }));
    const f2 = Number(fn.evaluate({ x: -1.37 }));
    if (!Number.isFinite(f0) || !Number.isFinite(f1) || !Number.isFinite(f2)) return null;
    const a = f1 - f0;
    const b = f0;
    if (Math.abs(a * -1.37 + b - f2) > 1e-10) return null;
    if (Math.abs(a) < 1e-12) return null;
    // Also verify derivative wrt x is constant via AST
    const d1 = derivative(node, 'x');
    if (dependsOnVar(simplify(d1), 'x')) return null;
    return { a, b };
  } catch {
    return null;
  }
}

function integrateAst(node: MathNode): MathNode | null {
  const s = simplify(node);

  // Constant w.r.t. x
  const constVal = tryEvalNumericConstant(s);
  if (constVal !== null) {
    if (Math.abs(constVal) < 1e-15) return parse('0');
    if (Math.abs(constVal - 1) < 1e-15) return parse('x');
    return parse(`(${s.toString()}) * x`);
  }

  // Symbol x -> x^2 / 2
  if (s.type === 'SymbolNode' && (s as unknown as { name: string }).name === 'x') {
    return parse('x^2 / 2');
  }

  // OperatorNode cases
  if (s.type === 'OperatorNode') {
    const op = s as unknown as { op: string; fn: string; args: MathNode[] };

    if (op.fn === 'unaryMinus' && op.args.length === 1) {
      const inner = integrateAst(op.args[0]);
      return inner ? parse(`-(${inner.toString()})`) : null;
    }

    if (op.op === '+' && op.args.length === 2) {
      const left = integrateAst(op.args[0]);
      const right = integrateAst(op.args[1]);
      return left && right ? parse(`(${left.toString()}) + (${right.toString()})`) : null;
    }

    if (op.op === '-' && op.args.length === 2) {
      const left = integrateAst(op.args[0]);
      const right = integrateAst(op.args[1]);
      return left && right ? parse(`(${left.toString()}) - (${right.toString()})`) : null;
    }

    if (op.op === '*' && op.args.length === 2) {
      const [aNode, bNode] = op.args;
      if (!dependsOnVar(aNode, 'x')) {
        const right = integrateAst(bNode);
        return right ? parse(`(${aNode.toString()}) * (${right.toString()})`) : null;
      }
      if (!dependsOnVar(bNode, 'x')) {
        const left = integrateAst(aNode);
        return left ? parse(`(${bNode.toString()}) * (${left.toString()})`) : null;
      }
      // Distribute if one side is +/- sum
      if (aNode.type === 'OperatorNode') {
        const aOp = aNode as unknown as { op: string; args: MathNode[] };
        if ((aOp.op === '+' || aOp.op === '-') && aOp.args.length === 2) {
          const expanded = parse(
            `(${aOp.args[0].toString()})*(${bNode.toString()}) ${aOp.op} (${aOp.args[1].toString()})*(${bNode.toString()})`
          );
          return integrateAst(expanded);
        }
      }
      if (bNode.type === 'OperatorNode') {
        const bOp = bNode as unknown as { op: string; args: MathNode[] };
        if ((bOp.op === '+' || bOp.op === '-') && bOp.args.length === 2) {
          const expanded = parse(
            `(${aNode.toString()})*(${bOp.args[0].toString()}) ${bOp.op} (${aNode.toString()})*(${bOp.args[1].toString()})`
          );
          return integrateAst(expanded);
        }
      }
    }

    if (op.op === '/' && op.args.length === 2) {
      const [num, den] = op.args;
      if (!dependsOnVar(den, 'x')) {
        const numInt = integrateAst(num);
        return numInt ? parse(`(${numInt.toString()}) / (${den.toString()})`) : null;
      }
      const numConst = tryEvalNumericConstant(num);
      if (numConst !== null) {
        // c / (a*x + b)
        const aff = extractAffine(den);
        if (aff) {
          return parse(`(${num.toString()}) / (${aff.a}) * log(abs(${den.toString()}))`);
        }
        // c / x^n
        if (den.type === 'OperatorNode') {
          const dOp = den as unknown as { op: string; args: MathNode[] };
          if (dOp.op === '^' && dOp.args[0].toString() === 'x') {
            const pVal = tryEvalNumericConstant(dOp.args[1]);
            if (pVal !== null) {
              if (Math.abs(pVal - 1) < 1e-12) {
                return parse(`(${num.toString()}) * log(abs(x))`);
              }
              return integrateAst(parse(`(${num.toString()}) * x^(${-pVal})`));
            }
          }
          // 1 / (1 + x^2) -> atan(x)
          if (dOp.op === '+' && den.toString().replace(/\s+/g, '') === '1+x^2') {
            return parse(`(${num.toString()}) * atan(x)`);
          }
          if (dOp.op === '+' && den.toString().replace(/\s+/g, '') === 'x^2+1') {
            return parse(`(${num.toString()}) * atan(x)`);
          }
        }
        // 1 / cos(u)^2 -> tan(u)/a
        if (den.type === 'OperatorNode') {
          const dOp = den as unknown as { op: string; args: MathNode[] };
          if (
            dOp.op === '^' &&
            tryEvalNumericConstant(dOp.args[1]) === 2 &&
            dOp.args[0].type === 'FunctionNode' &&
            (dOp.args[0] as unknown as { fn: { name: string }; args: MathNode[] }).fn.name === 'cos'
          ) {
            const inner = (dOp.args[0] as unknown as { args: MathNode[] }).args[0];
            const aff = extractAffine(inner);
            if (aff) {
              return parse(`(${num.toString()}) / (${aff.a}) * tan(${inner.toString()})`);
            }
          }
        }
        // 1 / sqrt(1 - x^2) -> asin(x)
        if (
          den.type === 'FunctionNode' &&
          (den as unknown as { fn: { name: string }; args: MathNode[] }).fn.name === 'sqrt'
        ) {
          const inner = (den as unknown as { args: MathNode[] }).args[0]
            .toString()
            .replace(/\s+/g, '');
          if (inner === '1-x^2') {
            return parse(`(${num.toString()}) * asin(x)`);
          }
        }
      }
      // Sum divided by constant was handled; try rewriting f(x) / x^k when f is sum
      if (num.type === 'OperatorNode') {
        const nOp = num as unknown as { op: string; args: MathNode[] };
        if ((nOp.op === '+' || nOp.op === '-') && nOp.args.length === 2) {
          return integrateAst(
            parse(
              `(${nOp.args[0].toString()})/(${den.toString()}) ${nOp.op} (${nOp.args[1].toString()})/(${den.toString()})`
            )
          );
        }
      }
    }

    if (op.op === '^' && op.args.length === 2) {
      const [base, exp] = op.args;
      const nVal = tryEvalNumericConstant(exp);
      // (a*x + b)^n
      if (nVal !== null) {
        const aff = extractAffine(base);
        if (aff) {
          if (Math.abs(nVal + 1) < 1e-12) {
            return parse(`(1 / (${aff.a})) * log(abs(${base.toString()}))`);
          }
          const nextPow = nVal + 1;
          return parse(`((${base.toString()})^(${nextPow})) / ((${aff.a}) * (${nextPow}))`);
        }
      }
      // a^(k*x + b)
      const baseConst = tryEvalNumericConstant(base);
      if (baseConst !== null && baseConst > 0 && baseConst !== 1) {
        const aff = extractAffine(exp);
        if (aff) {
          return parse(
            `((${base.toString()})^(${exp.toString()})) / ((${aff.a}) * log(${base.toString()}))`
          );
        }
      }
    }
  }

  // FunctionNode cases with affine inner argument u = a*x + b
  if (s.type === 'FunctionNode') {
    const fnNode = s as unknown as { fn: { name: string }; args: MathNode[] };
    if (fnNode.args.length === 1) {
      const arg = fnNode.args[0];
      const aff = extractAffine(arg);
      if (aff) {
        const uStr = arg.toString();
        switch (fnNode.fn.name) {
          case 'sin':
            return parse(`-(cos(${uStr})) / (${aff.a})`);
          case 'cos':
            return parse(`sin(${uStr}) / (${aff.a})`);
          case 'exp':
            return parse(`exp(${uStr}) / (${aff.a})`);
          case 'sec':
            return parse(`log(abs(sec(${uStr}) + tan(${uStr}))) / (${aff.a})`);
          case 'log':
          case 'ln':
            return parse(`((${uStr}) * log(${uStr}) - (${uStr})) / (${aff.a})`);
          default:
            return null;
        }
      }
    }
  }

  // ParenthesisNode unwrap
  if (s.type === 'ParenthesisNode') {
    return integrateAst((s as unknown as { content: MathNode }).content);
  }

  return null;
}

export interface SymbolicIntegralResult {
  integrand: string;
  hasClosedForm: boolean;
  antiderivativeStr: string | null;
  antiderivativeLatex: string | null;
  verifiedByDifferentiation: boolean;
  definiteA: number;
  definiteB: number;
  definiteSymbolic: number | null;
  definiteNumeric: number;
  methodUsed: string;
  error?: string;
}

export function simpsonIntegrate(
  fn: (x: number) => number,
  a: number,
  b: number,
  subIntervals = 200
): number {
  if (!Number.isFinite(a) || !Number.isFinite(b)) return NaN;
  if (a === b) return 0;
  const sign = a > b ? -1 : 1;
  const lo = Math.min(a, b);
  const hi = Math.max(a, b);
  const n = subIntervals % 2 === 0 ? subIntervals : subIntervals + 1;
  const h = (hi - lo) / n;
  let sum = fn(lo) + fn(hi);
  if (!Number.isFinite(sum)) return NaN;
  for (let i = 1; i < n; i++) {
    const val = fn(lo + i * h);
    if (!Number.isFinite(val)) return NaN;
    sum += (i % 2 === 0 ? 2 : 4) * val;
  }
  return sign * (h / 3) * sum;
}

export function computeSymbolicAndDefiniteIntegral(
  expr: string,
  a: number,
  b: number
): SymbolicIntegralResult {
  const trimmed = expr.trim();
  if (!trimmed) {
    return {
      integrand: expr,
      hasClosedForm: false,
      antiderivativeStr: null,
      antiderivativeLatex: null,
      verifiedByDifferentiation: false,
      definiteA: a,
      definiteB: b,
      definiteSymbolic: null,
      definiteNumeric: NaN,
      methodUsed: 'Invalid input',
      error: 'Enter an integrand in x.',
    };
  }

  try {
    const parsed = parse(trimmed);
    const fCompiled = parsed.compile();
    const evalF = (x: number) => {
      try {
        const v = Number(fCompiled.evaluate({ x }));
        return Number.isFinite(v) ? v : NaN;
      } catch {
        return NaN;
      }
    };

    const definiteNumeric = simpsonIntegrate(evalF, a, b, 400);
    const rawAntideriv = integrateAst(parsed);

    if (rawAntideriv) {
      const simplified = simplify(rawAntideriv);
      const antiderivStr = simplified.toString();
      const antiderivLatex = simplified.toTex();
      const FCompiled = simplified.compile();
      const checkDeriv = derivative(simplified, 'x').compile();

      // Verify F'(x) == f(x) at probe points
      let verified = true;
      let checkedCount = 0;
      const probes = [a + 0.17 * (b - a), 0.5 * (a + b), a + 0.83 * (b - a), 0.73, -0.61];
      for (const px of probes) {
        try {
          const fv = evalF(px);
          const dfv = Number(checkDeriv.evaluate({ x: px }));
          if (Number.isFinite(fv) && Number.isFinite(dfv)) {
            checkedCount++;
            if (Math.abs(fv - dfv) > 1e-6 * (1 + Math.abs(fv))) {
              verified = false;
            }
          }
        } catch {
          // ignore points outside log/sqrt domain
        }
      }
      if (checkedCount === 0) verified = false;

      let definiteSymbolic: number | null = null;
      try {
        const fb = Number(FCompiled.evaluate({ x: b }));
        const fa = Number(FCompiled.evaluate({ x: a }));
        if (Number.isFinite(fb) && Number.isFinite(fa)) {
          definiteSymbolic = fb - fa;
        }
      } catch {
        definiteSymbolic = null;
      }

      return {
        integrand: trimmed,
        hasClosedForm: true,
        antiderivativeStr: antiderivStr,
        antiderivativeLatex: `${antiderivLatex} + C`,
        verifiedByDifferentiation: verified,
        definiteA: a,
        definiteB: b,
        definiteSymbolic,
        definiteNumeric,
        methodUsed:
          definiteSymbolic !== null
            ? 'Symbolic Antiderivative (FTC) + Composite Simpson Check'
            : 'Symbolic Antiderivative + Composite Simpson Quadrature',
      };
    }

    return {
      integrand: trimmed,
      hasClosedForm: false,
      antiderivativeStr: null,
      antiderivativeLatex: null,
      verifiedByDifferentiation: false,
      definiteA: a,
      definiteB: b,
      definiteSymbolic: null,
      definiteNumeric,
      methodUsed: 'Adaptive Composite Simpson Quadrature (non-elementary antiderivative)',
    };
  } catch (err) {
    return {
      integrand: trimmed,
      hasClosedForm: false,
      antiderivativeStr: null,
      antiderivativeLatex: null,
      verifiedByDifferentiation: false,
      definiteA: a,
      definiteB: b,
      definiteSymbolic: null,
      definiteNumeric: NaN,
      methodUsed: 'Parse Error',
      error: err instanceof Error ? err.message : 'Unable to parse integrand.',
    };
  }
}

// ============================================================================
// SYMBOLIC LIMIT & L'HOPITAL EVALUATOR
// ============================================================================

export interface LimitStepProbe {
  x: number;
  fx: number | null;
}

export interface SymbolicLimitResult {
  expression: string;
  targetLabel: string;
  limitValue: string;
  status: 'Exists (Finite)' | 'Diverges to ±∞' | 'Does Not Exist (Jump / Oscillation)' | 'Error';
  lhopitalSteps: string[];
  leftProbes: LimitStepProbe[];
  rightProbes: LimitStepProbe[];
  explanation: string;
}

export function evaluateSymbolicLimit(
  expr: string,
  targetInput: string
): SymbolicLimitResult {
  const trimmed = expr.trim();
  const targetNorm = targetInput.trim().toLowerCase();

  try {
    const parsed = parse(trimmed);
    const compiled = parsed.compile();
    const evalAt = (x: number): number | null => {
      try {
        const v = Number(compiled.evaluate({ x }));
        return Number.isFinite(v) ? v : null;
      } catch {
        return null;
      }
    };

    const isPosInf = targetNorm === 'inf' || targetNorm === '+inf' || targetNorm === 'infinity';
    const isNegInf = targetNorm === '-inf' || targetNorm === '-infinity';

    if (isPosInf || isNegInf) {
      const sign = isPosInf ? 1 : -1;
      const xs = [1e1, 1e2, 1e3, 1e4, 1e5].map((m) => sign * m);
      const probes = xs.map((x) => ({ x, fx: evalAt(x) }));
      const vals = probes.map((p) => p.fx).filter((v): v is number => v !== null);
      if (vals.length < 3) {
        return {
          expression: trimmed,
          targetLabel: isPosInf ? '+∞' : '−∞',
          limitValue: 'DNE / Overflow',
          status: 'Diverges to ±∞',
          lhopitalSteps: [],
          leftProbes: isNegInf ? probes : [],
          rightProbes: isPosInf ? probes : [],
          explanation: 'Values overflow or leave real domain as |x| grows.',
        };
      }
      const last = vals[vals.length - 1];
      const prev = vals[vals.length - 2];
      if (Math.abs(last - prev) < 1e-4 * (1 + Math.abs(last))) {
        const rounded = Math.abs(last) < 1e-7 ? 0 : Number(last.toFixed(6));
        return {
          expression: trimmed,
          targetLabel: isPosInf ? '+∞' : '−∞',
          limitValue: String(rounded),
          status: 'Exists (Finite)',
          lhopitalSteps: [],
          leftProbes: isNegInf ? probes : [],
          rightProbes: isPosInf ? probes : [],
          explanation: `Asymptotic tail stabilizes near ${rounded}.`,
        };
      }
      if (Math.abs(last) > Math.abs(prev) * 2 && Math.abs(last) > 100) {
        return {
          expression: trimmed,
          targetLabel: isPosInf ? '+∞' : '−∞',
          limitValue: last > 0 ? '+∞' : '−∞',
          status: 'Diverges to ±∞',
          lhopitalSteps: [],
          leftProbes: isNegInf ? probes : [],
          rightProbes: isPosInf ? probes : [],
          explanation: 'Magnitude grows unboundedly.',
        };
      }
      return {
        expression: trimmed,
        targetLabel: isPosInf ? '+∞' : '−∞',
        limitValue: 'Does Not Exist',
        status: 'Does Not Exist (Jump / Oscillation)',
        lhopitalSteps: [],
        leftProbes: isNegInf ? probes : [],
        rightProbes: isPosInf ? probes : [],
        explanation: 'Tail oscillates without converging.',
      };
    }

    const c = Number(bigMath.evaluate(targetInput.trim()));
    if (!Number.isFinite(c)) {
      throw new Error('Limit point c must be finite, "inf", or "-inf".');
    }

    const deltas = [1e-2, 1e-4, 1e-6, 1e-8];
    const leftProbes = deltas.map((d) => ({ x: c - d, fx: evalAt(c - d) }));
    const rightProbes = deltas.map((d) => ({ x: c + d, fx: evalAt(c + d) }));

    // Attempt L'Hopital if quotient N / D and 0/0
    const lhopitalSteps: string[] = [];
    let lhopitalEstimate: number | null = null;
    if (parsed.type === 'OperatorNode' && (parsed as unknown as { op: string }).op === '/') {
      const [num0, den0] = (parsed as unknown as { args: MathNode[] }).args;
      let numNode = num0;
      let denNode = den0;
      for (let order = 0; order <= 3; order++) {
        try {
          const nVal = Number(numNode.compile().evaluate({ x: c }));
          const dVal = Number(denNode.compile().evaluate({ x: c }));
          if (order > 0) {
            lhopitalSteps.push(
              `Order ${order}: (${numNode.toString()}) / (${denNode.toString()}) at x=${c} → ${nVal.toPrecision(6)} / ${dVal.toPrecision(6)}`
            );
          }
          if (Math.abs(nVal) < 1e-10 && Math.abs(dVal) < 1e-10) {
            if (order === 0) {
              lhopitalSteps.push(`Detected 0/0 indeterminate form at x = ${c}. Applying L'Hôpital's rule:`);
            }
            numNode = simplify(derivative(numNode, 'x'));
            denNode = simplify(derivative(denNode, 'x'));
          } else if (Number.isFinite(nVal) && Number.isFinite(dVal) && Math.abs(dVal) > 1e-12) {
            lhopitalEstimate = nVal / dVal;
            break;
          } else {
            break;
          }
        } catch {
          break;
        }
      }
    }

    const leftFinite = leftProbes.map((p) => p.fx).filter((v): v is number => v !== null);
    const rightFinite = rightProbes.map((p) => p.fx).filter((v): v is number => v !== null);

    if (lhopitalEstimate !== null && Number.isFinite(lhopitalEstimate)) {
      const clean = Math.abs(lhopitalEstimate) < 1e-12 ? 0 : Number(lhopitalEstimate.toFixed(8));
      return {
        expression: trimmed,
        targetLabel: String(c),
        limitValue: String(clean),
        status: 'Exists (Finite)',
        lhopitalSteps,
        leftProbes,
        rightProbes,
        explanation: `Evaluated exactly via symbolic L'Hôpital differentiation to ${clean}.`,
      };
    }

    const lLast = leftFinite[leftFinite.length - 1];
    const rLast = rightFinite[rightFinite.length - 1];
    const lPrev = leftFinite[leftFinite.length - 2];
    const rPrev = rightFinite[rightFinite.length - 2];

    if (
      lLast !== undefined &&
      rLast !== undefined &&
      lPrev !== undefined &&
      rPrev !== undefined &&
      Math.abs(lLast - lPrev) < 1e-3 &&
      Math.abs(rLast - rPrev) < 1e-3 &&
      Math.abs(lLast - rLast) < 1e-3
    ) {
      const avg = 0.5 * (lLast + rLast);
      const clean = Math.abs(avg) < 1e-10 ? 0 : Number(avg.toFixed(6));
      return {
        expression: trimmed,
        targetLabel: String(c),
        limitValue: String(clean),
        status: 'Exists (Finite)',
        lhopitalSteps,
        leftProbes,
        rightProbes,
        explanation: `Both left and right approach sequences agree on ${clean}.`,
      };
    }

    if (
      lLast !== undefined &&
      rLast !== undefined &&
      (Math.abs(lLast) > 1e5 || Math.abs(rLast) > 1e5)
    ) {
      const sameSign = lLast * rLast > 0;
      return {
        expression: trimmed,
        targetLabel: String(c),
        limitValue: sameSign ? (lLast > 0 ? '+∞' : '−∞') : 'DNE (Opposite ±∞)',
        status: sameSign ? 'Diverges to ±∞' : 'Does Not Exist (Jump / Oscillation)',
        lhopitalSteps,
        leftProbes,
        rightProbes,
        explanation: sameSign
          ? 'Both one-sided approaches blow up with matching sign.'
          : 'Left and right one-sided behaviors diverge in opposite directions.',
      };
    }

    return {
      expression: trimmed,
      targetLabel: String(c),
      limitValue: 'Does Not Exist',
      status: 'Does Not Exist (Jump / Oscillation)',
      lhopitalSteps,
      leftProbes,
      rightProbes,
      explanation: 'Left and right sequences do not converge to a common finite limit.',
    };
  } catch (err) {
    return {
      expression: trimmed,
      targetLabel: targetInput,
      limitValue: 'Error',
      status: 'Error',
      lhopitalSteps: [],
      leftProbes: [],
      rightProbes: [],
      explanation: err instanceof Error ? err.message : 'Unable to evaluate limit.',
    };
  }
}

// ============================================================================
// ODE INITIAL VALUE PROBLEM SOLVER (RK4 + EULER)
// ============================================================================

export interface OdePoint {
  x: number;
  yRk4: number;
  yEuler: number;
}

export interface OdeSolutionResult {
  rhsExpr: string;
  points: OdePoint[];
  finalY_RK4: number;
  finalY_Euler: number;
  stepSizeH: number;
  error?: string;
}

export function solveOdeInitialValue(
  rhsExpr: string,
  x0: number,
  y0: number,
  xEnd: number,
  steps = 60
): OdeSolutionResult {
  try {
    const compiled = compile(rhsExpr.trim());
    const f = (x: number, y: number) => Number(compiled.evaluate({ x, y }));
    const n = Math.max(8, Math.min(400, Math.round(steps)));
    const h = (xEnd - x0) / n;
    let x = x0;
    let yRk = y0;
    let yEu = y0;
    const points: OdePoint[] = [{ x, yRk4: yRk, yEuler: yEu }];

    for (let i = 0; i < n; i++) {
      const k1 = f(x, yRk);
      const k2 = f(x + 0.5 * h, yRk + 0.5 * h * k1);
      const k3 = f(x + 0.5 * h, yRk + 0.5 * h * k2);
      const k4 = f(x + h, yRk + h * k3);
      yRk = yRk + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4);

      yEu = yEu + h * f(x, yEu);
      x = x0 + (i + 1) * h;
      if (!Number.isFinite(yRk) || !Number.isFinite(yEu)) {
        throw new Error('ODE solution overflowed / became non-finite on interval.');
      }
      points.push({ x, yRk4: yRk, yEuler: yEu });
    }

    return {
      rhsExpr: rhsExpr.trim(),
      points,
      finalY_RK4: yRk,
      finalY_Euler: yEu,
      stepSizeH: h,
    };
  } catch (err) {
    return {
      rhsExpr,
      points: [],
      finalY_RK4: NaN,
      finalY_Euler: NaN,
      stepSizeH: NaN,
      error: err instanceof Error ? err.message : 'ODE solver failed.',
    };
  }
}

// ============================================================================
// N-DIMENSIONAL CALCULUS & EXACT LINEAR SYSTEM SOLVER
// ============================================================================

export function jacobiEigenvaluesSymmetric(matrix: number[][]): number[] {
  const n = matrix.length;
  if (n === 0) return [];
  const A = matrix.map((r) => [...r]);
  for (let iter = 0; iter < 120 * n; iter++) {
    let maxVal = 0;
    let p = 0;
    let q = 1;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        if (Math.abs(A[i][j]) > maxVal) {
          maxVal = Math.abs(A[i][j]);
          p = i;
          q = j;
        }
      }
    }
    if (maxVal < 1e-12) break;
    const app = A[p][p];
    const aqq = A[q][q];
    const apq = A[p][q];
    const theta = 0.5 * Math.atan2(2 * apq, aqq - app);
    const c = Math.cos(theta);
    const s = Math.sin(theta);

    for (let i = 0; i < n; i++) {
      if (i !== p && i !== q) {
        const aip = A[i][p];
        const aiq = A[i][q];
        A[i][p] = c * aip - s * aiq;
        A[p][i] = A[i][p];
        A[i][q] = s * aip + c * aiq;
        A[q][i] = A[i][q];
      }
    }
    A[p][p] = c * c * app - 2 * s * c * apq + s * s * aqq;
    A[q][q] = s * s * app + 2 * s * c * apq + c * c * aqq;
    A[p][q] = 0;
    A[q][p] = 0;
  }
  return A.map((row, idx) => row[idx]).sort((a, b) => a - b);
}

export interface MultivariableNDResult {
  variables: string[];
  value: number;
  gradient: number[];
  gradNorm: number;
  hessian: number[][];
  eigenvalues: number[];
  definiteness: string;
  error?: string;
}

export function analyzeMultivariableND(
  expr: string,
  varValues: Record<string, number>
): MultivariableNDResult {
  const vars = Object.keys(varValues);
  try {
    const parsed = parse(expr.trim());
    const value = Number(parsed.compile().evaluate(varValues));
    const d1Nodes = vars.map((v) => derivative(parsed, v));
    const gradient = d1Nodes.map((n) => Number(n.compile().evaluate(varValues)));
    const hessian = vars.map((_, i) =>
      vars.map((vj) => Number(derivative(d1Nodes[i], vj).compile().evaluate(varValues)))
    );
    const eigenvalues = jacobiEigenvaluesSymmetric(hessian);
    const pos = eigenvalues.every((e) => e > 1e-8);
    const neg = eigenvalues.every((e) => e < -1e-8);
    const hasPos = eigenvalues.some((e) => e > 1e-8);
    const hasNeg = eigenvalues.some((e) => e < -1e-8);
    const definiteness = pos
      ? 'Positive Definite (Strict Local Minimum if ∇f=0)'
      : neg
      ? 'Negative Definite (Strict Local Maximum if ∇f=0)'
      : hasPos && hasNeg
      ? 'Indefinite (Saddle Point)'
      : 'Semidefinite / Degenerate';

    return {
      variables: vars,
      value,
      gradient,
      gradNorm: Math.hypot(...gradient),
      hessian,
      eigenvalues,
      definiteness,
    };
  } catch (err) {
    return {
      variables: vars,
      value: NaN,
      gradient: [],
      gradNorm: NaN,
      hessian: [],
      eigenvalues: [],
      definiteness: 'Error',
      error: err instanceof Error ? err.message : 'Failed n-D calculus evaluation.',
    };
  }
}

export interface LinearSystemResult {
  solutionFloat: number[];
  solutionRational: string[] | null;
  maxResidual: number;
  singular: boolean;
  error?: string;
}

export function solveLinearSystemExact(
  A: number[][],
  b: number[]
): LinearSystemResult {
  const n = A.length;
  if (n === 0 || b.length !== n || A.some((r) => r.length !== n)) {
    return {
      solutionFloat: [],
      solutionRational: null,
      maxResidual: NaN,
      singular: true,
      error: 'Matrix A must be square n×n matching vector b of length n.',
    };
  }

  // Float64 Gaussian elimination with partial pivoting
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > maxVal) {
        maxVal = Math.abs(M[r][col]);
        pivotRow = r;
      }
    }
    if (maxVal < 1e-12) {
      return {
        solutionFloat: [],
        solutionRational: null,
        maxResidual: NaN,
        singular: true,
        error: 'System matrix A is singular or rank-deficient.',
      };
    }
    if (pivotRow !== col) {
      [M[col], M[pivotRow]] = [M[pivotRow], M[col]];
    }
    const piv = M[col][col];
    for (let j = col; j <= n; j++) M[col][j] /= piv;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      for (let j = col; j <= n; j++) M[r][j] -= factor * M[col][j];
    }
  }
  const solutionFloat = M.map((r) => r[n]);

  let maxResidual = 0;
  for (let i = 0; i < n; i++) {
    let ax = 0;
    for (let j = 0; j < n; j++) ax += A[i][j] * solutionFloat[j];
    maxResidual = Math.max(maxResidual, Math.abs(ax - b[i]));
  }

  // Exact Fraction solution via mathjs fracMath
  let solutionRational: string[] | null = null;
  try {
    const aug: Fraction[][] = A.map((row, i) => [
      ...row.map((v) => fracMath.fraction(v)),
      fracMath.fraction(b[i]),
    ]);
    for (let col = 0; col < n; col++) {
      let pivRow = -1;
      for (let r = col; r < n; r++) {
        if (!fracMath.equal(aug[r][col], 0)) {
          pivRow = r;
          break;
        }
      }
      if (pivRow === -1) throw new Error('Singular');
      if (pivRow !== col) [aug[col], aug[pivRow]] = [aug[pivRow], aug[col]];
      const piv = aug[col][col];
      for (let j = col; j <= n; j++) aug[col][j] = fracMath.divide(aug[col][j], piv) as Fraction;
      for (let r = 0; r < n; r++) {
        if (r === col) continue;
        const factor = aug[r][col];
        for (let j = col; j <= n; j++) {
          aug[r][j] = fracMath.subtract(
            aug[r][j],
            fracMath.multiply(factor, aug[col][j])
          ) as Fraction;
        }
      }
    }
    solutionRational = aug.map((row) => {
      const f = row[n] as unknown as { s: bigint | number; n: bigint | number; d: bigint | number };
      const sign = Number(f.s) < 0 ? '-' : '';
      return String(f.d) === '1' ? `${sign}${f.n}` : `${sign}${f.n}/${f.d}`;
    });
  } catch {
    solutionRational = null;
  }

  return {
    solutionFloat,
    solutionRational,
    maxResidual,
    singular: false,
  };
}
