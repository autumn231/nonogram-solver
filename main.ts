import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Cell states: 1 = empty (.), 2 = filled (#), 3 = unknown (?)

interface LineInfo {
  isRow: boolean;
  index: number;
  len: number;
  clues: Int32Array;
  k: number;
  sumClues: number;
  slack: number;
  minStart: Int32Array;
}

class Rng {
  private s: number;
  constructor(seed: number) {
    this.s = (seed | 0) || 1;
  }
  next(): number {
    let x = this.s;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    this.s = x;
    return (x >>> 0) / 4294967296;
  }
}

class NonogramSolver {
  readonly W: number;
  readonly H: number;
  readonly N: number;
  readonly numLines: number;
  readonly lines: LineInfo[];
  readonly maxL: number;

  readonly grid: Uint8Array;
  readonly lineUnk: Int32Array;
  readonly lineFill: Int32Array;
  readonly lineEmpty: Int32Array;

  readonly trail: Int32Array;
  trailTop = 0;
  rootMark = 0;

  // Min-heap priority queue for line propagation
  readonly heap: Int32Array;
  readonly heapKey: Int32Array;
  readonly inQueue: Uint8Array;
  heapSize = 0;

  // Scratch buffers for exact line DP
  readonly lineBuf: Uint8Array;
  readonly prefFill: Int32Array;
  readonly prefEmpty: Int32Array;
  readonly fwd: Uint8Array;
  readonly bwd: Uint8Array;
  readonly fillDiff: Int32Array;
  readonly emptyDiff: Int32Array;

  // Scratch buffers for sum-product Belief Propagation
  readonly msgRowToCol: Float64Array;
  readonly msgColToRow: Float64Array;
  readonly w0: Float64Array;
  readonly w1: Float64Array;
  readonly bpFwd: Float64Array;
  readonly bpBwd: Float64Array;
  readonly bpDiff: Float64Array;
  readonly rounded: Uint8Array;
  readonly agree: Uint8Array;
  readonly lineSat: Uint8Array;

  // Deterministic work counter & budget
  work = 0;
  budget = 0;
  aborted = false;
  conflicts = 0;
  solved = false;

  constructor(W: number, H: number, rowClues: number[][], colClues: number[][]) {
    this.W = W;
    this.H = H;
    this.N = W * H;
    this.numLines = H + W;
    this.maxL = Math.max(W, H);

    this.lines = new Array(this.numLines);
    let maxStates = 1;
    for (let r = 0; r < H; r++) {
      const info = this.makeLineInfo(true, r, W, rowClues[r]!);
      this.lines[r] = info;
      const st = info.k * (info.slack + 1);
      if (st > maxStates) maxStates = st;
    }
    for (let c = 0; c < W; c++) {
      const info = this.makeLineInfo(false, c, H, colClues[c]!);
      this.lines[H + c] = info;
      const st = info.k * (info.slack + 1);
      if (st > maxStates) maxStates = st;
    }

    this.grid = new Uint8Array(this.N).fill(3);
    this.lineUnk = new Int32Array(this.numLines);
    this.lineFill = new Int32Array(this.numLines);
    this.lineEmpty = new Int32Array(this.numLines);
    for (let i = 0; i < this.numLines; i++) this.lineUnk[i] = this.lines[i]!.len;

    this.trail = new Int32Array(this.N);
    this.heap = new Int32Array(this.numLines);
    this.heapKey = new Int32Array(this.numLines);
    this.inQueue = new Uint8Array(this.numLines);

    this.lineBuf = new Uint8Array(this.maxL);
    this.prefFill = new Int32Array(this.maxL + 1);
    this.prefEmpty = new Int32Array(this.maxL + 1);
    this.fwd = new Uint8Array(maxStates);
    this.bwd = new Uint8Array(maxStates);
    this.fillDiff = new Int32Array(this.maxL + 1);
    this.emptyDiff = new Int32Array(this.maxL + 1);

    this.msgRowToCol = new Float64Array(this.N).fill(0.5);
    this.msgColToRow = new Float64Array(this.N).fill(0.5);
    this.w0 = new Float64Array(this.maxL);
    this.w1 = new Float64Array(this.maxL);
    this.bpFwd = new Float64Array(maxStates);
    this.bpBwd = new Float64Array(maxStates);
    this.bpDiff = new Float64Array(this.maxL + 1);
    this.rounded = new Uint8Array(this.N);
    this.agree = new Uint8Array(this.N);
    this.lineSat = new Uint8Array(this.numLines);
  }

  private makeLineInfo(isRow: boolean, index: number, len: number, raw: number[]): LineInfo {
    const filtered = raw.length === 1 && raw[0] === 0 ? [] : raw;
    const k = filtered.length;
    const clues = new Int32Array(k);
    const minStart = new Int32Array(k);
    let sum = 0;
    let pos = 0;
    for (let i = 0; i < k; i++) {
      const v = filtered[i]!;
      clues[i] = v;
      minStart[i] = pos;
      sum += v;
      pos += v + 1;
    }
    const slack = len - (k === 0 ? 0 : sum + k - 1);
    return { isRow, index, len, clues, k, sumClues: sum, slack, minStart };
  }

  private pushLine(li: number): void {
    if (this.inQueue[li]) return;
    this.inQueue[li] = 1;
    const key = (this.lines[li]!.slack << 8) + this.lineUnk[li]!;
    let idx = this.heapSize++;
    const heap = this.heap;
    const heapKey = this.heapKey;
    heap[idx] = li;
    heapKey[idx] = key;
    while (idx > 0) {
      const p = (idx - 1) >> 1;
      if (heapKey[p]! <= heapKey[idx]!) break;
      const tl = heap[p]!;
      const tk = heapKey[p]!;
      heap[p] = heap[idx]!;
      heapKey[p] = heapKey[idx]!;
      heap[idx] = tl;
      heapKey[idx] = tk;
      idx = p;
    }
  }

  private popLine(): number {
    const heap = this.heap;
    const heapKey = this.heapKey;
    const top = heap[0]!;
    this.inQueue[top] = 0;
    const n = --this.heapSize;
    if (n > 0) {
      const li = heap[n]!;
      const key = heapKey[n]!;
      let idx = 0;
      while (true) {
        const l = (idx << 1) + 1;
        if (l >= n) break;
        const r = l + 1;
        const best = r < n && heapKey[r]! < heapKey[l]! ? r : l;
        if (key <= heapKey[best]!) break;
        heap[idx] = heap[best]!;
        heapKey[idx] = heapKey[best]!;
        idx = best;
      }
      heap[idx] = li;
      heapKey[idx] = key;
    }
    return top;
  }

  private clearQueue(): void {
    for (let i = 0; i < this.heapSize; i++) this.inQueue[this.heap[i]!] = 0;
    this.heapSize = 0;
  }

  assign(cell: number, val: number): boolean {
    const cur = this.grid[cell]!;
    if (cur === val) return true;
    if (cur !== 3) return false;
    this.grid[cell] = val;
    this.trail[this.trailTop++] = cell;
    const r = (cell / this.W) | 0;
    const c = cell - r * this.W;
    const ci = this.H + c;
    this.lineUnk[r]!--;
    this.lineUnk[ci]!--;
    if (val === 2) {
      this.lineFill[r]!++;
      this.lineFill[ci]!++;
    } else {
      this.lineEmpty[r]!++;
      this.lineEmpty[ci]!++;
    }
    this.pushLine(r);
    this.pushLine(ci);
    return true;
  }

  undoTo(mark: number): void {
    const grid = this.grid;
    const trail = this.trail;
    const W = this.W;
    const H = this.H;
    const lineUnk = this.lineUnk;
    const lineFill = this.lineFill;
    const lineEmpty = this.lineEmpty;
    while (this.trailTop > mark) {
      const cell = trail[--this.trailTop]!;
      const val = grid[cell]!;
      grid[cell] = 3;
      const r = (cell / W) | 0;
      const c = cell - r * W;
      const ci = H + c;
      lineUnk[r]!++;
      lineUnk[ci]!++;
      if (val === 2) {
        lineFill[r]!--;
        lineFill[ci]!--;
      } else {
        lineEmpty[r]!--;
        lineEmpty[ci]!--;
      }
    }
  }

  private solveLine(li: number): boolean {
    const info = this.lines[li]!;
    const L = info.len;
    const k = info.k;
    const slack = info.slack;
    if (slack < 0 || this.lineFill[li]! > info.sumClues || L - this.lineEmpty[li]! < info.sumClues) {
      return false;
    }

    const start = info.isRow ? info.index * this.W : info.index;
    const stride = info.isRow ? 1 : this.W;
    const grid = this.grid;

    if (k === 0) {
      if (this.lineFill[li]! > 0) return false;
      if (this.lineUnk[li]! > 0) {
        for (let i = 0, p = start; i < L; i++, p += stride) {
          if (grid[p] === 3) this.assign(p, 1);
        }
      }
      return true;
    }

    const line = this.lineBuf;
    const prefFill = this.prefFill;
    const prefEmpty = this.prefEmpty;
    prefFill[0] = 0;
    prefEmpty[0] = 0;
    for (let i = 0, p = start; i < L; i++, p += stride) {
      const v = grid[p]!;
      line[i] = v;
      prefFill[i + 1] = prefFill[i]! + (v === 2 ? 1 : 0);
      prefEmpty[i + 1] = prefEmpty[i]! + (v === 1 ? 1 : 0);
    }

    const S = slack + 1;
    this.work += k * S;
    if (this.work >= this.budget) {
      this.aborted = true;
      return false;
    }

    const clues = info.clues;
    const minStart = info.minStart;
    const fwd = this.fwd;
    const bwd = this.bwd;

    const c0 = clues[0]!;
    for (let d = 0; d <= slack; d++) {
      const e = d + c0;
      fwd[d] = prefFill[d] === 0 && prefEmpty[e] === prefEmpty[d] && (e === L || line[e] !== 2) ? 1 : 0;
    }

    for (let j = 1; j < k; j++) {
      const cj = clues[j]!;
      const ms = minStart[j]!;
      const prevOff = (j - 1) * S;
      const curOff = j * S;
      let reach = 0;
      for (let d = 0; d <= slack; d++) {
        const s = ms + d;
        if (d > 0 && line[s - 1] === 2) reach = 0;
        if (fwd[prevOff + d]) reach = 1;
        fwd[curOff + d] =
          reach && prefEmpty[s + cj] === prefEmpty[s] && (s + cj === L || line[s + cj] !== 2) ? 1 : 0;
      }
    }

    const lastOff = (k - 1) * S;
    const cLast = clues[k - 1]!;
    const msLast = minStart[k - 1]!;
    const totalFill = prefFill[L]!;
    let anyValid = 0;
    for (let d = 0; d <= slack; d++) {
      const e = msLast + d + cLast;
      if (fwd[lastOff + d] && prefFill[e] === totalFill) {
        bwd[lastOff + d] = 1;
        anyValid = 1;
      } else {
        bwd[lastOff + d] = 0;
      }
    }
    if (!anyValid) return false;

    for (let j = k - 2; j >= 0; j--) {
      const msNext = minStart[j + 1]!;
      const curOff = j * S;
      const nextOff = (j + 1) * S;
      let reach = 0;
      for (let d = slack; d >= 0; d--) {
        if (d < slack && line[msNext + d] === 2) reach = 0;
        if (bwd[nextOff + d]) reach = 1;
        bwd[curOff + d] = fwd[curOff + d] && reach ? 1 : 0;
      }
    }

    if (this.lineUnk[li] === 0) return true;

    const fillDiff = this.fillDiff;
    const emptyDiff = this.emptyDiff;
    fillDiff.fill(0, 0, L + 1);
    emptyDiff.fill(0, 0, L + 1);

    for (let j = 0; j < k; j++) {
      const cj = clues[j]!;
      const ms = minStart[j]!;
      const off = j * S;
      for (let d = 0; d <= slack; d++) {
        if (bwd[off + d]) {
          fillDiff[ms + d]!++;
          fillDiff[ms + d + cj]!--;
        }
      }
    }
    for (let d = slack; d >= 0; d--) {
      if (bwd[d]) {
        if (d > 0) {
          emptyDiff[0]!++;
          emptyDiff[d]!--;
        }
        break;
      }
    }
    for (let d = 0; d <= slack; d++) {
      if (bwd[lastOff + d]) {
        const minE = msLast + d + cLast;
        if (minE < L) {
          emptyDiff[minE]!++;
          emptyDiff[L]!--;
        }
        break;
      }
    }
    for (let j = 0; j < k - 1; j++) {
      const msNext = minStart[j + 1]!;
      const off = j * S;
      const nextOff = (j + 1) * S;
      let minE = -1;
      for (let d = 0; d <= slack; d++) {
        const sNext = msNext + d;
        if (d > 0 && line[sNext - 1] === 2) minE = -1;
        if (bwd[off + d] && minE === -1) minE = sNext - 1;
        if (bwd[nextOff + d] && minE !== -1) {
          emptyDiff[minE]!++;
          emptyDiff[sNext]!--;
        }
      }
    }

    let fAcc = 0;
    let eAcc = 0;
    for (let i = 0, p = start; i < L; i++, p += stride) {
      fAcc += fillDiff[i]!;
      eAcc += emptyDiff[i]!;
      if (line[i] === 3) {
        const mask = (eAcc > 0 ? 1 : 0) | (fAcc > 0 ? 2 : 0);
        if (mask === 0) return false;
        if (mask !== 3) this.assign(p, mask);
      }
    }
    return true;
  }

  propagate(): boolean {
    while (this.heapSize > 0) {
      if (!this.solveLine(this.popLine())) {
        this.clearQueue();
        if (!this.aborted) this.conflicts++;
        return false;
      }
    }
    return true;
  }

  private bpUpdateLine(li: number, damping: number): number {
    const info = this.lines[li]!;
    if (this.lineUnk[li] === 0) return 0;
    const L = info.len;
    const k = info.k;
    const slack = info.slack;
    if (k === 0) return 0;

    const start = info.isRow ? info.index * this.W : info.index;
    const stride = info.isRow ? 1 : this.W;
    const inMsg = info.isRow ? this.msgColToRow : this.msgRowToCol;
    const outMsg = info.isRow ? this.msgRowToCol : this.msgColToRow;
    const w0 = this.w0;
    const w1 = this.w1;
    const grid = this.grid;

    for (let i = 0, p = start; i < L; i++, p += stride) {
      const v = grid[p]!;
      if (v === 2) {
        w1[i] = 1.0;
        w0[i] = 0.0;
      } else if (v === 1) {
        w1[i] = 0.0;
        w0[i] = 1.0;
      } else {
        const m = inMsg[p]!;
        w1[i] = m;
        w0[i] = 1.0 - m;
      }
    }

    const S = slack + 1;
    this.work += k * S;
    if (this.work >= this.budget) {
      this.aborted = true;
      return 0;
    }

    const clues = info.clues;
    const minStart = info.minStart;
    const fwd = this.bpFwd;
    const bwd = this.bpBwd;

    const c0 = clues[0]!;
    let pref0 = 1.0;
    let maxV = 0.0;
    for (let d = 0; d <= slack; d++) {
      let bw = pref0;
      if (bw > 0) for (let t = d; t < d + c0; t++) bw *= w1[t]!;
      fwd[d] = bw;
      if (bw > maxV) maxV = bw;
      pref0 *= w0[d]!;
    }
    if (maxV === 0) return 0;
    const inv0 = 1.0 / maxV;
    for (let d = 0; d <= slack; d++) fwd[d]! *= inv0;

    for (let j = 1; j < k; j++) {
      const cj = clues[j]!;
      const ms = minStart[j]!;
      const prevOff = (j - 1) * S;
      const curOff = j * S;
      let acc = 0.0;
      maxV = 0.0;
      for (let d = 0; d <= slack; d++) {
        const s = ms + d;
        acc = (acc + fwd[prevOff + d]!) * w0[s - 1]!;
        let bw = acc;
        if (bw > 0) for (let t = s; t < s + cj; t++) bw *= w1[t]!;
        fwd[curOff + d] = bw;
        if (bw > maxV) maxV = bw;
      }
      if (maxV === 0) return 0;
      const inv = 1.0 / maxV;
      for (let d = 0; d <= slack; d++) fwd[curOff + d]! *= inv;
    }

    const lastOff = (k - 1) * S;
    const cLast = clues[k - 1]!;
    const msLast = minStart[k - 1]!;
    let suf0 = 1.0;
    maxV = 0.0;
    for (let d = slack; d >= 0; d--) {
      bwd[lastOff + d] = suf0;
      if (suf0 > maxV) maxV = suf0;
      if (d > 0) suf0 *= w0[msLast + d + cLast - 1]!;
    }
    if (maxV > 0) {
      const inv = 1.0 / maxV;
      for (let d = 0; d <= slack; d++) bwd[lastOff + d]! *= inv;
    }

    for (let j = k - 2; j >= 0; j--) {
      const msNext = minStart[j + 1]!;
      const cNext = clues[j + 1]!;
      const curOff = j * S;
      const nextOff = (j + 1) * S;
      let acc = 0.0;
      maxV = 0.0;
      for (let d = slack; d >= 0; d--) {
        const g = msNext + d;
        let bw = bwd[nextOff + d]!;
        if (bw > 0) for (let t = g; t < g + cNext; t++) bw *= w1[t]!;
        acc = acc * w0[g]! + bw;
        const val = acc * w0[g - 1]!;
        bwd[curOff + d] = val;
        if (val > maxV) maxV = val;
      }
      if (maxV === 0) return 0;
      const inv = 1.0 / maxV;
      for (let d = 0; d <= slack; d++) bwd[curOff + d]! *= inv;
    }

    const diff = this.bpDiff;
    diff.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const cj = clues[j]!;
      const ms = minStart[j]!;
      const off = j * S;
      let Z = 0.0;
      for (let d = 0; d <= slack; d++) Z += fwd[off + d]! * bwd[off + d]!;
      if (Z <= 0) return 0;
      const invZ = 1.0 / Z;
      for (let d = 0; d <= slack; d++) {
        const pr = fwd[off + d]! * bwd[off + d]! * invZ;
        if (pr > 0) {
          const s = ms + d;
          diff[s]! += pr;
          diff[s + cj]! -= pr;
        }
      }
    }

    let accP = 0.0;
    let maxDelta = 0.0;
    for (let i = 0, p = start; i < L; i++, p += stride) {
      accP += diff[i]!;
      if (grid[p] === 3) {
        let m1 = accP;
        if (m1 < 1e-6) m1 = 1e-6;
        else if (m1 > 1 - 1e-6) m1 = 1 - 1e-6;
        const prior = inMsg[p]!;
        const num = m1 / prior;
        const den = num + (1.0 - m1) / (1.0 - prior);
        let cav = num / den;
        if (cav < 1e-4) cav = 1e-4;
        else if (cav > 1 - 1e-4) cav = 1 - 1e-4;
        const oldM = outMsg[p]!;
        const newM = damping * oldM + (1 - damping) * cav;
        outMsg[p] = newM;
        const delta = Math.abs(newM - oldM);
        if (delta > maxDelta) maxDelta = delta;
      }
    }
    return maxDelta;
  }

  private runBP(iters: number, damping: number, firstNoDamp: boolean, tol: number): void {
    for (let it = 0; it < iters && !this.aborted; it++) {
      const d = firstNoDamp && it === 0 ? 0.0 : damping;
      let maxD = 0.0;
      for (let r = 0; r < this.H && !this.aborted; r++) {
        const md = this.bpUpdateLine(r, d);
        if (md > maxD) maxD = md;
      }
      for (let c = 0; c < this.W && !this.aborted; c++) {
        const md = this.bpUpdateLine(this.H + c, d);
        if (md > maxD) maxD = md;
      }
      if (it >= 1 && maxD < tol) break;
    }
  }

  private initMessages(rng: Rng | null, noise: number): void {
    if (!rng || noise <= 0) {
      this.msgRowToCol.fill(0.5);
      this.msgColToRow.fill(0.5);
    } else {
      for (let i = 0; i < this.N; i++) {
        this.msgRowToCol[i] = 0.5 + (rng.next() - 0.5) * noise;
        this.msgColToRow[i] = 0.5 + (rng.next() - 0.5) * noise;
      }
    }
  }

  private checkLineArray(li: number, arr: Uint8Array): boolean {
    const info = this.lines[li]!;
    const L = info.len;
    const k = info.k;
    const clues = info.clues;
    const start = info.isRow ? info.index * this.W : info.index;
    const stride = info.isRow ? 1 : this.W;
    let ci = 0;
    let run = 0;
    for (let i = 0, p = start; i < L; i++, p += stride) {
      if (arr[p] === 2) run++;
      else if (run > 0) {
        if (ci >= k || clues[ci] !== run) return false;
        ci++;
        run = 0;
      }
    }
    if (run > 0) {
      if (ci >= k || clues[ci] !== run) return false;
      ci++;
    }
    return ci === k;
  }

  private exactSearch(conflictLimit: number): boolean {
    if (this.trailTop === this.N) return true;
    if (this.aborted || this.conflicts >= conflictLimit) return false;

    const W = this.W;
    const H = this.H;
    const grid = this.grid;
    const lineUnk = this.lineUnk;
    let bestCell = -1;
    let bestScore = 1e9;
    let bestVal = 2;

    for (let r = 0; r < H; r++) {
      const ru = lineUnk[r]!;
      if (ru === 0) continue;
      const off = r * W;
      for (let c = 0; c < W; c++) {
        const cell = off + c;
        if (grid[cell] !== 3) continue;
        const cu = lineUnk[H + c]!;
        const sc = (ru < cu ? ru : cu) * 256 + ru + cu;
        if (sc < bestScore) {
          bestScore = sc;
          bestCell = cell;
          const m1 = this.msgRowToCol[cell]!;
          const m2 = this.msgColToRow[cell]!;
          bestVal = m1 * m2 >= (1 - m1) * (1 - m2) ? 2 : 1;
        }
      }
    }
    if (bestCell < 0) return this.trailTop === this.N;

    const v1 = bestVal;
    const v2 = v1 === 2 ? 1 : 2;
    const mark = this.trailTop;
    if (this.assign(bestCell, v1) && this.propagate()) {
      if (this.exactSearch(conflictLimit)) return true;
    }
    this.undoTo(mark);
    if (this.aborted || this.conflicts >= conflictLimit) return false;

    if (this.assign(bestCell, v2) && this.propagate()) {
      if (this.exactSearch(conflictLimit)) return true;
    }
    this.undoTo(mark);
    return false;
  }

  // Iterated BP + Agree-Lock (locks cells in satisfied rows & cols where both BP messages strongly agree)
  private tryIteratedAgreeLock(
    damping: number,
    iters: number,
    rng: Rng | null,
    noise: number,
    keepProb: number
  ): boolean {
    const startMark = this.trailTop;
    this.initMessages(rng, noise);

    for (let round = 0; round < 5 && !this.aborted; round++) {
      this.runBP(round === 0 ? iters : 120, damping, round === 0 && !rng, 1e-4);
      if (this.aborted) break;

      const rounded = this.rounded;
      const agree = this.agree;
      const grid = this.grid;
      const r2c = this.msgRowToCol;
      const c2r = this.msgColToRow;

      for (let i = 0; i < this.N; i++) {
        if (grid[i] !== 3) {
          rounded[i] = grid[i]!;
          agree[i] = 1;
        } else {
          const m1 = r2c[i]!;
          const m2 = c2r[i]!;
          rounded[i] = m1 * m2 >= (1 - m1) * (1 - m2) ? 2 : 1;
          agree[i] = (m1 > 0.99 && m2 > 0.99) || (m1 < 0.01 && m2 < 0.01) ? 1 : 0;
        }
      }

      const sat = this.lineSat;
      let satCount = 0;
      for (let li = 0; li < this.numLines; li++) {
        if (this.checkLineArray(li, rounded)) {
          sat[li] = 1;
          satCount++;
        } else {
          sat[li] = 0;
        }
      }

      // Direct solution check
      if (satCount === this.numLines) {
        const m = this.trailTop;
        let ok = true;
        for (let i = 0; i < this.N; i++) {
          if (grid[i] === 3 && !this.assign(i, rounded[i]!)) {
            ok = false;
            break;
          }
        }
        if (ok && this.propagate()) return true;
        this.undoTo(m);
      }

      // Lock cells where row & col are both satisfied and both messages agree
      const beforeLock = this.trailTop;
      let ok = true;
      const kp = round === 0 ? keepProb : 1.0;
      for (let r = 0; r < this.H && ok; r++) {
        if (!sat[r]) continue;
        const off = r * this.W;
        for (let c = 0; c < this.W; c++) {
          if (!sat[this.H + c]) continue;
          const cell = off + c;
          if (grid[cell] === 3 && agree[cell] && (kp >= 1.0 || (rng && rng.next() < kp))) {
            if (!this.assign(cell, rounded[cell]!)) {
              ok = false;
              break;
            }
          }
        }
      }

      if (!ok || !this.propagate()) {
        this.undoTo(startMark);
        return false;
      }

      const rem = this.N - this.trailTop;
      if (rem === 0) return true;
      if (rem <= 900) {
        if (this.exactSearch(this.conflicts + 2500)) return true;
        this.undoTo(startMark);
        return false;
      }

      // If lock made no progress, break out
      if (this.trailTop === beforeLock) break;
      this.initMessages(null, 0);
    }

    this.undoTo(startMark);
    return false;
  }

  // BP-Guided Decimation fallback (with deterministic noise/jitter)
  private tryBPDecimation(
    damping: number,
    stepIters: number,
    rng: Rng | null,
    noise: number,
    jitter: number
  ): boolean {
    const startMark = this.trailTop;
    this.initMessages(rng, noise);
    let step = 0;

    while (this.trailTop < this.N && !this.aborted) {
      const rem = this.N - this.trailTop;
      if (rem <= 180) {
        if (this.exactSearch(this.conflicts + 1500)) return true;
        this.undoTo(startMark);
        return false;
      }

      this.runBP(step === 0 ? 35 : stepIters, damping, step === 0 && !rng, 2e-3);
      if (this.aborted) break;
      step++;

      const grid = this.grid;
      const r2c = this.msgRowToCol;
      const c2r = this.msgColToRow;
      let bestCell = -1;
      let bestScore = -1;
      let bestVal = 2;

      for (let cell = 0; cell < this.N; cell++) {
        if (grid[cell] !== 3) continue;
        const m1 = r2c[cell]!;
        const m2 = c2r[cell]!;
        const p1 = m1 * m2;
        const p0 = (1 - m1) * (1 - m2);
        const p = p1 / (p1 + p0);
        const conf = Math.abs(p - 0.5);
        const sc = rng && jitter > 0 ? conf + rng.next() * jitter : conf;
        if (sc > bestScore) {
          bestScore = sc;
          bestCell = cell;
          bestVal = p >= 0.5 ? 2 : 1;
        }
      }
      if (bestCell < 0) break;

      const m = this.trailTop;
      if (this.assign(bestCell, bestVal) && this.propagate()) continue;
      this.undoTo(m);
      if (this.aborted) break;
      if (this.assign(bestCell, bestVal === 2 ? 1 : 2) && this.propagate()) continue;
      this.undoTo(startMark);
      return false;
    }

    if (this.trailTop === this.N) return true;
    this.undoTo(startMark);
    return false;
  }

  init(): boolean {
    this.work = 0;
    this.budget = 2_000_000;
    this.aborted = false;
    for (let i = 0; i < this.numLines; i++) this.pushLine(i);
    if (!this.propagate()) return false;
    this.rootMark = this.trailTop;
    if (this.trailTop === this.N) {
      this.solved = true;
      return true;
    }
    return false;
  }

  solvePass1(budget: number): boolean {
    if (this.solved) return true;
    this.budget = this.work + budget;
    this.aborted = false;
    this.undoTo(this.rootMark);

    const rem = this.N - this.trailTop;
    if (rem <= 250) {
      if (this.exactSearch(this.conflicts + 50000)) {
        this.solved = true;
        return true;
      }
      this.undoTo(this.rootMark);
    }

    // Stage 1: Fast Iterated Agree-Lock BP (solves ~95% of 40-70 puzzles in 50-400ms!)
    const fastDamps = [0.5, 0.7];
    for (const d of fastDamps) {
      if (this.aborted) break;
      if (this.tryIteratedAgreeLock(d, 220, null, 0, 1.0)) {
        this.solved = true;
        return true;
      }
    }

    // Stage 2: Randomized LNS Agree-Lock + Perturbed BP Decimation
    const trials: [number, number, number, number][] = [
      [0.6, 0.0, 0.65, 101],
      [0.5, 0.15, 0.7, 202],
      [0.75, 0.2, 0.65, 303],
      [0.55, 0.35, 0.55, 404],
    ];
    for (const [d, noise, kp, seed] of trials) {
      if (this.aborted) break;
      if (this.tryIteratedAgreeLock(d, 200, new Rng(seed), noise, kp)) {
        this.solved = true;
        return true;
      }
    }

    if (!this.aborted && this.tryBPDecimation(0.5, 2, null, 0, 0)) {
      this.solved = true;
      return true;
    }
    return false;
  }

  solvePass2(extraBudget: number): boolean {
    if (this.solved) return true;
    this.budget = this.work + extraBudget;
    this.aborted = false;
    this.undoTo(this.rootMark);

    const damps = [0.6, 0.5, 0.7, 0.45, 0.8, 0.55, 0.65, 0.4];
    for (let r = 0; r < 24 && !this.aborted; r++) {
      const d = damps[r % damps.length]!;
      const rng = new Rng(0x9e3779b9 ^ ((r + 1) * 0x85ebca6b));
      if (r % 2 === 0) {
        const noise = 0.1 + (r % 5) * 0.12;
        const kp = 0.5 + (r % 3) * 0.15;
        if (this.tryIteratedAgreeLock(d, 220, rng, noise, kp)) {
          this.solved = true;
          return true;
        }
      } else {
        const noise = 0.2 + (r % 4) * 0.18;
        const jitter = 0.02 + (r % 3) * 0.02;
        if (this.tryBPDecimation(d, 2, rng, noise, jitter)) {
          this.solved = true;
          return true;
        }
      }
    }
    return false;
  }

  formatOutput(): string {
    const W = this.W;
    const H = this.H;
    const grid = this.grid;
    const rows: string[] = new Array(H);
    for (let r = 0; r < H; r++) {
      let s = '';
      const off = r * W;
      for (let c = 0; c < W; c++) s += grid[off + c] === 2 ? '#' : '.';
      rows[r] = s;
    }
    return rows.join('\n') + '\n';
  }
}

function parsePuzzle(text: string): { W: number; H: number; rows: number[][]; cols: number[][] } {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0]!.trim().split(/\s+/).map(Number) as [number, number];
  const rows: number[][] = new Array(H);
  for (let r = 0; r < H; r++) rows[r] = lines[1 + r]!.trim().split(/\s+/).map(Number);
  const cols: number[][] = new Array(W);
  for (let c = 0; c < W; c++) cols[c] = lines[1 + H + c]!.trim().split(/\s+/).map(Number);
  return { W, H, rows, cols };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();

const solvers: { id: string; solver: NonogramSolver }[] = [];
let totalWork = 0;
const GLOBAL_BUDGET = 450_000_000;

// Pass 1: Initialize and fast-solve all puzzles
for (const id of ids) {
  const raw = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const { W, H, rows, cols } = parsePuzzle(raw);
  const solver = new NonogramSolver(W, H, rows, cols);
  solver.init();
  const p1Budget = solver.N <= 1000 ? 5_000_000 : solver.N <= 2500 ? 25_000_000 : 55_000_000;
  solver.solvePass1(p1Budget);
  totalWork += solver.work;
  solvers.push({ id, solver });
}

// Pass 2: Share remaining deterministic global budget across any still-unsolved puzzles
const unsolved = solvers.filter((x) => !x.solver.solved);
if (unsolved.length > 0 && totalWork < GLOBAL_BUDGET) {
  let remBudget = GLOBAL_BUDGET - totalWork;
  for (let i = 0; i < unsolved.length; i++) {
    const share = Math.floor(remBudget / (unsolved.length - i));
    const entry = unsolved[i]!;
    const before = entry.solver.work;
    entry.solver.solvePass2(share);
    remBudget -= entry.solver.work - before;
  }
}

for (const { id, solver } of solvers) {
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), solver.formatOutput());
}
