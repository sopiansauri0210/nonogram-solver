// Deterministic nonogram solver for the make.fun bounty.
// Method: exact line solving by forward/backward DP (no placement
// enumeration, so sparse lines cannot blow up), fixed-point propagation
// with a dirty-line queue, and deterministic recursive search branching
// on the placements of the most constrained line (fewest placements,
// counted by DP; single-cell branching as fallback).
// The search budget is counted in line-solves (work), never in wall
// time, so two runs produce byte-identical output.
import { readdirSync, readFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

type Puzzle = { w: number; h: number; rows: number[][]; cols: number[][] };
const U = 0;
const F = 1;
const E = 2;

const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const DEBUG = process.env.NONO_DEBUG === '1';

// Global work budget (line-solves) for the whole set; shared out across
// the instances, smallest first, so leftovers roll to the big puzzles.
const TOTAL_WORK = 300000;
let work = 0;
let workLimit = 0;
let budgetExceeded = false;

// Scratch buffers, sized once for the largest line we will ever see.
const MAXL = 128;
const MAXK = 128;
const W = MAXK + 1;
const fwd = new Uint8Array((MAXL + 1) * (MAXK + 1));
const bwd = new Uint8Array((MAXL + 1) * (MAXK + 1));
const cnt = new Float64Array((MAXL + 1) * (MAXK + 1));
const fillPref = new Int32Array(MAXL + 1);
const lineBuf = new Int8Array(MAXL);
const emp = new Uint8Array(MAXL);
const fil = new Uint8Array(MAXL);
const diff = new Int32Array(MAXL + 1);
const canEmptyArr = new Uint8Array(MAXL);

function parse(s: string): Puzzle {
  const a = s.trim().split(/\n/).map((x) => x.trim()).filter((x) => x.length > 0);
  const parts = a[0].split(/\s+/).map(Number);
  const w = parts[0];
  const h = parts[1];
  const cv = (x: string): number[] => (x === '0' ? [] : x.split(/\s+/).map(Number));
  return { w, h, rows: a.slice(1, 1 + h).map(cv), cols: a.slice(1 + h, 1 + h + w).map(cv) };
}

// Solve one line in place. known[i] is U/F/E.
// Returns 0 = contradiction, 1 = no change, 2 = changed.
function solveLine(known: Int8Array, L: number, clue: number[]): number {
  work++;
  if (work > workLimit) budgetExceeded = true;
  const k = clue.length;
  let unknowns = 0;
  for (let i = 0; i < L; i++) {
    emp[i] = known[i] !== F ? 1 : 0;
    fil[i] = known[i] !== E ? 1 : 0;
    if (known[i] === U) unknowns++;
  }
  fillPref[0] = 0;
  for (let i = 0; i < L; i++) fillPref[i + 1] = fillPref[i] + (fil[i] ? 0 : 1);
  // fwd[i][j]: first j blocks fit in the first i cells.
  for (let i = 0; i <= L; i++) for (let j = 0; j <= k; j++) fwd[i * W + j] = 0;
  fwd[0] = 1;
  for (let i = 1; i <= L; i++) fwd[i * W] = fwd[(i - 1) * W] && emp[i - 1] ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (emp[i - 1] && fwd[(i - 1) * W + j]) v = 1;
      else {
        const s = i - len;
        if (s >= 0 && fillPref[i] - fillPref[s] === 0 && (s === 0 ? fwd[j - 1] : (emp[s - 1] && fwd[(s - 1) * W + j - 1]))) v = 1;
      }
      fwd[i * W + j] = v;
    }
  }
  if (!fwd[L * W + k]) return 0;
  if (unknowns === 0) return 1;
  // bwd[i][j]: last j blocks fit in the suffix starting at cell i.
  for (let i = 0; i <= L; i++) for (let j = 0; j <= k; j++) bwd[i * W + j] = 0;
  bwd[L * W] = 1;
  for (let i = L - 1; i >= 0; i--) bwd[i * W] = bwd[(i + 1) * W] && emp[i] ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[k - j];
    for (let i = L - 1; i >= 0; i--) {
      let v = 0;
      if (emp[i] && bwd[(i + 1) * W + j]) v = 1;
      else {
        const e = i + len;
        if (e <= L && fillPref[e] - fillPref[i] === 0 && (e === L ? bwd[L * W + j - 1] : (emp[e] && bwd[(e + 1) * W + j - 1]))) v = 1;
      }
      bwd[i * W + j] = v;
    }
  }
  // canEmpty[q]: some split of the blocks leaves q empty.
  for (let q = 0; q < L; q++) {
    let ce = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[q * W + j] && bwd[(q + 1) * W + k - j]) { ce = 1; break; }
    }
    canEmptyArr[q] = ce;
  }
  // canFill[q]: difference array over all valid block placements.
  for (let i = 0; i <= L; i++) diff[i] = 0;
  for (let b = 0; b < k; b++) {
    const len = clue[b];
    for (let s = 0; s + len <= L; s++) {
      const e = s + len;
      if (fillPref[e] - fillPref[s] !== 0) continue;
      if (s === 0 ? b !== 0 : !(emp[s - 1] && fwd[(s - 1) * W + b])) continue;
      if (e === L ? k - b - 1 !== 0 : !(emp[e] && bwd[(e + 1) * W + k - b - 1])) continue;
      diff[s]++;
      diff[e]--;
    }
  }
  let changed = 0;
  let run = 0;
  for (let q = 0; q < L; q++) {
    run += diff[q];
    const canFill = run > 0 ? 1 : 0;
    const canEmpty = canEmptyArr[q];
    const cur = known[q];
    if (cur === F && !canFill) return 0;
    if (cur === E && !canEmpty) return 0;
    if (cur === U) {
      if (canFill && !canEmpty) { known[q] = F; changed = 1; }
      else if (canEmpty && !canFill) { known[q] = E; changed = 1; }
      else if (!canFill && !canEmpty) return 0;
    }
  }
  return changed ? 2 : 1;
}

// Count the placements of a line (capped), by DP. Returns the count.
function countPlacements(known: Int8Array, L: number, clue: number[]): number {
  const k = clue.length;
  const CAP = 100000;
  for (let i = 0; i < L; i++) {
    emp[i] = known[i] !== F ? 1 : 0;
    fil[i] = known[i] !== E ? 1 : 0;
  }
  fillPref[0] = 0;
  for (let i = 0; i < L; i++) fillPref[i + 1] = fillPref[i] + (fil[i] ? 0 : 1);
  for (let i = 0; i <= L; i++) for (let j = 0; j <= k; j++) cnt[i * W + j] = 0;
  cnt[0] = 1;
  for (let i = 1; i <= L; i++) cnt[i * W] = emp[i - 1] ? cnt[(i - 1) * W] : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = emp[i - 1] ? cnt[(i - 1) * W + j] : 0;
      const s = i - len;
      if (s >= 0 && fillPref[i] - fillPref[s] === 0) {
        v += s === 0 ? cnt[j - 1] : (emp[s - 1] ? cnt[(s - 1) * W + j - 1] : 0);
      }
      cnt[i * W + j] = v > CAP ? CAP : v;
    }
  }
  return cnt[L * W + k];
}

// Enumerate all placements of a line as BigInt masks. Returns null if
// there are more than maxOut placements (aborts early).
function enumPlacements(known: Int8Array, L: number, clue: number[], maxOut: number): bigint[] | null {
  const out: bigint[] = [];
  const k = clue.length;
  const suffix = new Int32Array(k + 1);
  for (let i = k - 1; i >= 0; i--) suffix[i] = suffix[i + 1] + clue[i] + (i + 1 < k ? 1 : 0);
  const rec = (j: number, pos: number, mask: bigint): boolean => {
    if (out.length > maxOut) return false;
    if (j === k) {
      for (let i = 0; i < L; i++) if (known[i] === F && (mask & (1n << BigInt(i))) === 0n) return true;
      out.push(mask);
      return true;
    }
    const len = clue[j];
    const max = L - suffix[j];
    for (let st = pos; st <= max; st++) {
      const e = st + len;
      let ok = true;
      for (let i = st; i < e; i++) if (known[i] === E) { ok = false; break; }
      if (!ok) continue;
      if (st > 0 && known[st - 1] === F) continue;
      if (j < k - 1 && known[e] === F) continue;
      if (!rec(j + 1, e + 1, mask | (((1n << BigInt(len)) - 1n) << BigInt(st)))) return false;
    }
    return true;
  };
  if (!rec(0, 0, 0n)) return null;
  return out;
}

// Propagate to a fixed point. Seeds select the initially dirty lines:
// (-1,-1) = every line; (r,c) = row r and column c (one changed cell);
// (r,-1) = row r plus every column (a whole row was assigned);
// (-1,c) = column c plus every row. Returns false on contradiction
// or budget exhaustion.
function propagate(p: Puzzle, g: Int8Array, seedRow: number, seedCol: number): boolean {
  const rowDirty = new Uint8Array(p.h);
  const colDirty = new Uint8Array(p.w);
  const rowStack: number[] = [];
  const colStack: number[] = [];
  if (seedRow < 0 && seedCol < 0) {
    for (let y = 0; y < p.h; y++) { rowDirty[y] = 1; rowStack.push(y); }
    for (let x = 0; x < p.w; x++) { colDirty[x] = 1; colStack.push(x); }
  } else if (seedRow >= 0 && seedCol < 0) {
    rowDirty[seedRow] = 1; rowStack.push(seedRow);
    for (let x = 0; x < p.w; x++) { colDirty[x] = 1; colStack.push(x); }
  } else if (seedRow < 0 && seedCol >= 0) {
    colDirty[seedCol] = 1; colStack.push(seedCol);
    for (let y = 0; y < p.h; y++) { rowDirty[y] = 1; rowStack.push(y); }
  } else {
    rowDirty[seedRow] = 1; rowStack.push(seedRow);
    colDirty[seedCol] = 1; colStack.push(seedCol);
  }
  while (rowStack.length > 0 || colStack.length > 0) {
    while (rowStack.length > 0) {
      const y = rowStack.pop() as number;
      rowDirty[y] = 0;
      for (let x = 0; x < p.w; x++) lineBuf[x] = g[y * p.w + x];
      const r = solveLine(lineBuf, p.w, p.rows[y]);
      if (r === 0) return false;
      if (budgetExceeded) return false;
      if (r === 2) {
        for (let x = 0; x < p.w; x++) {
          if (g[y * p.w + x] !== lineBuf[x]) {
            g[y * p.w + x] = lineBuf[x];
            if (!colDirty[x]) { colDirty[x] = 1; colStack.push(x); }
          }
        }
      }
    }
    while (colStack.length > 0) {
      const x = colStack.pop() as number;
      colDirty[x] = 0;
      for (let y = 0; y < p.h; y++) lineBuf[y] = g[y * p.w + x];
      const r = solveLine(lineBuf, p.h, p.cols[x]);
      if (r === 0) return false;
      if (budgetExceeded) return false;
      if (r === 2) {
        for (let y = 0; y < p.h; y++) {
          if (g[y * p.w + x] !== lineBuf[y]) {
            g[y * p.w + x] = lineBuf[y];
            if (!rowDirty[y]) { rowDirty[y] = 1; rowStack.push(y); }
          }
        }
      }
    }
  }
  return true;
}

function solvePuzzle(p: Puzzle, cap: number): Int8Array {
  const g = new Int8Array(p.w * p.h);
  let best = g.slice();
  let bestKnown = 0;
  const startWork = work;
  workLimit = startWork + cap;

  // Cell probing on a propagated grid: try every unknown cell both ways.
  // A value that contradicts is ruled out (adopt the other trial's whole
  // propagated grid); cells where both trials agree are fixed. Repeats
  // until a full pass changes nothing. Returns 0 = contradiction,
  // 1 = stuck, 2 = solved. Mutates state in place.
  const probeRoot = (state: Int8Array): number => {
    const N = p.w * p.h;
    const isSolved = (a: Int8Array): boolean => {
      for (let i = 0; i < N; i++) if (a[i] === U) return false;
      return true;
    };
    for (let pass = 0; pass < 100; pass++) {
      let changed = false;
      for (let cell = 0; cell < N; cell++) {
        if (state[cell] !== U) continue;
        if (budgetExceeded) return 1;
        const r = cell / p.w | 0;
        const c = cell - r * p.w;
        const trialF = state.slice();
        trialF[cell] = F;
        budgetExceeded = false;
        const okF = propagate(p, trialF, r, c);
        if (budgetExceeded) return 1;
        if (okF && isSolved(trialF)) { state.set(trialF); return 2; }
        const trialE = state.slice();
        trialE[cell] = E;
        budgetExceeded = false;
        const okE = propagate(p, trialE, r, c);
        if (budgetExceeded) return 1;
        if (okE && isSolved(trialE)) { state.set(trialE); return 2; }
        if (!okF && !okE) return 0;
        if (!okF) { state.set(trialE); changed = true; continue; }
        if (!okE) { state.set(trialF); changed = true; continue; }
        let cellChanged = false;
        for (let i = 0; i < N; i++) {
          if (state[i] === U && trialF[i] !== U && trialF[i] === trialE[i]) {
            state[i] = trialF[i];
            cellChanged = true;
            changed = true;
          }
        }
        if (cellChanged) {
          budgetExceeded = false;
          const okP = propagate(p, state, -1, -1);
          if (budgetExceeded) return 1;
          if (!okP) return 0;
          if (isSolved(state)) return 2;
        }
      }
      if (!changed) return 1;
    }
    return 1;
  };
  const probeLines = (state: Int8Array): number => {
    const LP_MAX = 0;
    if (LP_MAX <= 0) return 1;
    let changedAny = false;
    for (let kind = 0; kind < 2; kind++) {
      const n = kind === 0 ? p.h : p.w;
      const len = kind === 0 ? p.w : p.h;
      const clues = kind === 0 ? p.rows : p.cols;
      for (let z = 0; z < n; z++) {
        if (budgetExceeded) return 1;
        let hasU = false;
        for (let q = 0; q < len; q++) {
          const v = kind === 0 ? state[z * p.w + q] : state[q * p.w + z];
          if (v === U) { hasU = true; break; }
        }
        if (!hasU) continue;
        for (let q = 0; q < len; q++) lineBuf[q] = kind === 0 ? state[z * p.w + q] : state[q * p.w + z];
        const c = countPlacements(lineBuf, len, clues[z]);
        if (c <= 1 || c > LP_MAX) continue;
        const ps = enumPlacements(lineBuf, len, clues[z], LP_MAX);
        if (!ps) continue;
        const surv: Int8Array[] = [];
        for (const mask of ps) {
          const ng = state.slice();
          for (let q = 0; q < len; q++) {
            const idx = kind === 0 ? z * p.w + q : q * p.w + z;
            ng[idx] = (mask & (1n << BigInt(q))) !== 0n ? F : E;
          }
          budgetExceeded = false;
          const okP = propagate(p, ng, kind === 0 ? z : -1, kind === 0 ? -1 : z);
          if (budgetExceeded) return 1;
          if (okP) surv.push(ng);
        }
        if (surv.length === 0) return 0;
        for (let i = 0; i < state.length; i++) {
          if (state[i] !== U) continue;
          const v0 = surv[0][i];
          if (v0 === U) continue;
          let all = true;
          for (let s = 1; s < surv.length; s++) {
            if (surv[s][i] !== v0) { all = false; break; }
          }
          if (all) { state[i] = v0; changedAny = true; }
        }
      }
    }
    if (changedAny) {
      budgetExceeded = false;
      const okP = propagate(p, state, -1, -1);
      if (budgetExceeded) return 1;
      if (!okP) return 0;
    }
    return changedAny ? 2 : 1;
  };


  let nNodes = 0, nPlaceBranch = 0, nCellBranch = 0, maxDepth = 0, nProbe = 0;
  const visit = (state: Int8Array, sr: number, sc: number, depth: number): boolean => {
    nNodes++; if (depth > maxDepth) maxDepth = depth;
    if (process.env.V_LOG === "1" && nNodes <= 200) console.error("  node d=" + depth + " work=" + (work - startWork));
    if (budgetExceeded || work >= workLimit) { budgetExceeded = true; return false; }
    if (!propagate(p, state, sr, sc)) return false;
    if (budgetExceeded) return false;
    // Record the propagated partial grid before probing, so an
    // expensive or failing probe can never lose it.
    {
      let k0 = 0;
      let s0 = true;
      for (let i = 0; i < state.length; i++) {
        if (state[i] !== U) k0++;
        else s0 = false;
      }
      if (k0 > bestKnown) { bestKnown = k0; best = state.slice(); }
      if (s0) { best = state.slice(); return true; }
    }
    if (depth <= 2) { nProbe++;
      const pr = probeRoot(state);
      if (DEBUG) {
        let kk = 0;
        for (let i = 0; i < state.length; i++) if (state[i] !== U) kk++;
        console.error('probe pr=' + pr + ' known=' + kk + '/' + state.length + ' work=' + (work - startWork));
      }
      if (pr === 0) return false;
      if (pr === 2) { best = state.slice(); bestKnown = p.w * p.h; return true; }
      const lp = probeLines(state);
      if (lp === 0) return false;
    }
    let known = 0;
    let solved = true;
    for (let i = 0; i < state.length; i++) {
      if (state[i] !== U) known++;
      else solved = false;
    }
    if (known > bestKnown) { bestKnown = known; best = state.slice(); }
    if (solved) { best = state.slice(); return true; }
    if (budgetExceeded) return false;
    // Find the unsolved line with the fewest placements (DP count).
    let pickKind = -1;
    let pickIdx = -1;
    let pickCount = 0;
    for (let kind = 0; kind < 2; kind++) {
      const n = kind === 0 ? p.h : p.w;
      const len = kind === 0 ? p.w : p.h;
      const clues = kind === 0 ? p.rows : p.cols;
      for (let z = 0; z < n; z++) {
        let hasU = false;
        for (let q = 0; q < len; q++) {
          const v = kind === 0 ? state[z * p.w + q] : state[q * p.w + z];
          if (v === U) { hasU = true; break; }
        }
        if (!hasU) continue;
        for (let q = 0; q < len; q++) lineBuf[q] = kind === 0 ? state[z * p.w + q] : state[q * p.w + z];
        const c = countPlacements(lineBuf, len, clues[z]);
        if (c <= 1) continue;
        if (pickKind < 0 || c < pickCount) { pickKind = kind; pickIdx = z; pickCount = c; }
      }
    }
    if (process.env.V_LOG === "1" && nNodes <= 200) console.error("  pick d=" + depth + " kind=" + pickKind + " idx=" + pickIdx + " count=" + pickCount + " work=" + (work - startWork));
    if (pickKind >= 0 && pickCount <= 5000) { nPlaceBranch++;
      const len = pickKind === 0 ? p.w : p.h;
      for (let q = 0; q < len; q++) lineBuf[q] = pickKind === 0 ? state[pickIdx * p.w + q] : state[q * p.w + pickIdx];
      const clues = pickKind === 0 ? p.rows[pickIdx] : p.cols[pickIdx];
      const ps = enumPlacements(lineBuf, len, clues, 5000);
      if (ps) {
        let orderedPs: bigint[] = ps;
        const PP_MAX = 0;
        const PP_DEPTH = 0;
        if (PP_MAX > 0 && ps.length <= PP_MAX && depth <= PP_DEPTH) {
          const scored: { m: bigint; kc: number }[] = [];
          let ppBudget = false;
          for (const mask of orderedPs) {
            const ng = state.slice();
            for (let q = 0; q < len; q++) {
              const idx = pickKind === 0 ? pickIdx * p.w + q : q * p.w + pickIdx;
              ng[idx] = (mask & (1n << BigInt(q))) !== 0n ? F : E;
            }
            budgetExceeded = false;
            const okP = propagate(p, ng, pickKind === 0 ? pickIdx : -1, pickKind === 0 ? -1 : pickIdx);
            if (budgetExceeded) { ppBudget = true; break; }
            if (okP) {
              let kc = 0;
              for (let i = 0; i < ng.length; i++) if (ng[i] !== U) kc++;
              scored.push({ m: mask, kc });
            }
          }
          if (!ppBudget && scored.length > 0) {
            scored.sort((a, b) => b.kc - a.kc);
            orderedPs = scored.map((s) => s.m);
          }
        }
        for (const mask of orderedPs) {
          const ng = state.slice();
          for (let q = 0; q < len; q++) {
            const idx = pickKind === 0 ? pickIdx * p.w + q : q * p.w + pickIdx;
            ng[idx] = (mask & (1n << BigInt(q))) !== 0n ? F : E;
          }
          if (visit(ng, pickKind === 0 ? pickIdx : -1, pickKind === 0 ? -1 : pickIdx, depth + 1)) return true;
          if (budgetExceeded) return false;
        }
        return false;
      }
    }
    if (process.env.V_LOG === "1" && nNodes <= 200) console.error("  cell-fallback d=" + depth + " work=" + (work - startWork));
    nCellBranch++;
    // Fallback: branch on one unknown cell of the most constrained line.
    const rowU = new Int32Array(p.h);
    const colU = new Int32Array(p.w);
    for (let y = 0; y < p.h; y++) {
      for (let x = 0; x < p.w; x++) {
        if (state[y * p.w + x] === U) { rowU[y]++; colU[x]++; }
      }
    }
    let br = -1;
    let bc = -1;
    let bScore = 0;
    for (let y = 0; y < p.h; y++) {
      for (let x = 0; x < p.w; x++) {
        if (state[y * p.w + x] !== U) continue;
        const s = rowU[y] + colU[x];
        if (br < 0 || s < bScore) { br = y; bc = x; bScore = s; }
      }
    }
    for (const v of [F, E]) {
      const ng = state.slice();
      ng[br * p.w + bc] = v;
      if (visit(ng, br, bc, depth + 1)) return true;
      if (budgetExceeded) return false;
    }
    return false;
  };
  budgetExceeded = false;
  visit(g, -1, -1, 0);
  if (DEBUG) console.error('solved work=' + (work - startWork) + ' bestKnown=' + bestKnown + '/' + (p.w * p.h));
  return best;
}

function text(p: Puzzle, g: Int8Array): string {
  let s = '';
  for (let y = 0; y < p.h; y++) {
    for (let x = 0; x < p.w; x++) s += g[y * p.w + x] === F ? '#' : '.';
    s += '\n';
  }
  return s;
}

const ids = readdirSync(inputDir).sort();
const items = ids.map((id) => ({ id, p: parse(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8')) }));
// Smallest first so the big puzzles inherit the leftover work budget.
items.sort((a, b) => (a.p.w * a.p.h - b.p.w * b.p.h) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
let used = 0;
for (let i = 0; i < items.length; i++) {
  const remain = items.length - i;
  let cap = Math.floor((TOTAL_WORK - used) / remain);
  // Medium puzzles (<= 2500 cells) get a floor so a probe-heavy one is
  // never starved by the fair split; big puzzles only get leftovers.
  const cells = items[i].p.w * items[i].p.h;
  const MED_FLOOR = 250000;
  const BIG_CAP = 5000;
  if (cells <= 2500 && cap < MED_FLOOR) cap = Math.min(MED_FLOOR, TOTAL_WORK - used);
  if (cells > 2500 && BIG_CAP > 0 && cap > BIG_CAP) cap = BIG_CAP;
  const before = work;
  const g = solvePuzzle(items[i].p, cap);
  used += work - before;
  budgetExceeded = false;
  if (DEBUG) console.error(items[i].id + ' cap=' + cap + ' used=' + (work - before));
  mkdirSync(join(outputDir, items[i].id), { recursive: true });
  writeFileSync(join(outputDir, items[i].id, 'solution.txt'), text(items[i].p, g));
}
