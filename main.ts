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

  // Scratch buffers for sum-product Belief Propagation & LLR-RBP + RRR
  readonly msgRowToCol: Float64Array;
  readonly msgColToRow: Float64Array;
  readonly hExt: Float64Array;
  readonly w0: Float64Array;
  readonly w1: Float64Array;
  readonly bpFwd: Float64Array;
  readonly bpBwd: Float64Array;
  readonly bpBlockW: Float64Array;
  readonly bpDiff: Float64Array;
  readonly rrrX: Float64Array;
  readonly rrrRef: Float64Array;
  readonly rrrA: Uint8Array;
  readonly rrrB: Uint8Array;
  readonly rrrPrefCost: Float64Array;
  readonly rrrPrevIdx: Int32Array;
  readonly rBad: Uint8Array;
  readonly cBad: Uint8Array;
  readonly snapBucket: Uint8Array;
  readonly snapCount: Int32Array;
  readonly probeList: Int32Array;
  readonly lineW: Float64Array;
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
    this.hExt = new Float64Array(this.N);
    this.w0 = new Float64Array(this.maxL);
    this.w1 = new Float64Array(this.maxL);
    this.bpFwd = new Float64Array(maxStates);
    this.bpBwd = new Float64Array(maxStates);
    this.bpBlockW = new Float64Array(maxStates);
    this.bpDiff = new Float64Array(this.maxL + 1);
    this.rrrX = new Float64Array(this.N);
    this.rrrRef = new Float64Array(this.N);
    this.rrrA = new Uint8Array(this.N);
    this.rrrB = new Uint8Array(this.N);
    this.rrrPrefCost = new Float64Array(this.maxL + 1);
    this.rrrPrevIdx = new Int32Array(maxStates);
    this.rBad = new Uint8Array(this.H);
    this.cBad = new Uint8Array(this.W);
    this.snapBucket = new Uint8Array(this.N);
    this.snapCount = new Int32Array(64);
    this.probeList = new Int32Array(24);
    this.lineW = new Float64Array(this.numLines).fill(1.0);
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
      const li = this.popLine();
      if (!this.solveLine(li)) {
        this.clearQueue();
        if (!this.aborted) {
          this.conflicts++;
          this.lineW[li]! += 1.0;
        }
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
    const blockW = this.bpBlockW;

    const c0 = clues[0]!;
    let pref0 = 1.0;
    let maxV = 0.0;
    for (let d = 0; d <= slack; d++) {
      let bw = 1.0;
      for (let t = d; t < d + c0; t++) bw *= w1[t]!;
      blockW[d] = bw;
      const v = pref0 * bw;
      fwd[d] = v;
      if (v > maxV) maxV = v;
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
        let bw = 1.0;
        for (let t = s; t < s + cj; t++) bw *= w1[t]!;
        blockW[curOff + d] = bw;
        const v = acc * bw;
        fwd[curOff + d] = v;
        if (v > maxV) maxV = v;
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
      const curOff = j * S;
      const nextOff = (j + 1) * S;
      let acc = 0.0;
      maxV = 0.0;
      for (let d = slack; d >= 0; d--) {
        const g = msNext + d;
        const bw = bwd[nextOff + d]! * blockW[nextOff + d]!;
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
      for (let d = 0; d <= slack; d++) {
        const v = fwd[off + d]! * bwd[off + d]!;
        fwd[off + d] = v;
        Z += v;
      }
      if (Z <= 0) return 0;
      const invZ = 1.0 / Z;
      for (let d = 0; d <= slack; d++) {
        const pr = fwd[off + d]! * invZ;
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
        const num = m1 * (1.0 - prior);
        const den = num + (1.0 - m1) * prior;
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

  private exactSearch(conflictLimit: number, useWdeg = false): boolean {
    if (this.trailTop === this.N) return true;
    if (this.aborted || this.conflicts >= conflictLimit) return false;
    this.work += this.N >> 3;
    if (this.work >= this.budget) {
      this.aborted = true;
      return false;
    }

    const W = this.W;
    const H = this.H;
    const grid = this.grid;
    const lineUnk = this.lineUnk;
    const lineW = this.lineW;
    let bestCell = -1;
    let bestScore = 1e9;
    let bestVal = 2;

    for (let r = 0; r < H; r++) {
      const ru = lineUnk[r]!;
      if (ru === 0) continue;
      const rw = lineW[r]!;
      const off = r * W;
      for (let c = 0; c < W; c++) {
        const cell = off + c;
        if (grid[cell] !== 3) continue;
        const cu = lineUnk[H + c]!;
        const sc = useWdeg
          ? (ru < cu ? ru : cu) / (rw + lineW[H + c]!)
          : (ru < cu ? ru : cu) * 256 + ru + cu;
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
      if (this.exactSearch(conflictLimit, useWdeg)) return true;
    }
    this.undoTo(mark);
    if (this.aborted || this.conflicts >= conflictLimit) return false;

    if (this.assign(bestCell, v2) && this.propagate()) {
      if (this.exactSearch(conflictLimit, useWdeg)) return true;
    }
    this.undoTo(mark);
    return false;
  }

  private probeRoot(maxProbes: number): boolean {
    const W = this.W;
    const H = this.H;
    const grid = this.grid;
    const lineUnk = this.lineUnk;
    const list = this.probeList;
    const scores = new Int32Array(maxProbes);
    let cnt = 0;

    for (let r = 0; r < H; r++) {
      const ru = lineUnk[r]!;
      if (ru === 0) continue;
      const off = r * W;
      for (let c = 0; c < W; c++) {
        const cell = off + c;
        if (grid[cell] !== 3) continue;
        const cu = lineUnk[H + c]!;
        const sc = (ru < cu ? ru : cu) * 256 + ru + cu;
        if (cnt < maxProbes) {
          let pos = cnt++;
          while (pos > 0 && sc < scores[pos - 1]!) {
            scores[pos] = scores[pos - 1]!;
            list[pos] = list[pos - 1]!;
            pos--;
          }
          scores[pos] = sc;
          list[pos] = cell;
        } else if (sc < scores[maxProbes - 1]!) {
          let pos = maxProbes - 1;
          while (pos > 0 && sc < scores[pos - 1]!) {
            scores[pos] = scores[pos - 1]!;
            list[pos] = list[pos - 1]!;
            pos--;
          }
          scores[pos] = sc;
          list[pos] = cell;
        }
      }
    }

    for (let i = 0; i < cnt && !this.aborted; i++) {
      const cell = list[i]!;
      if (grid[cell] !== 3) continue;
      const m1 = this.msgRowToCol[cell]!;
      const m2 = this.msgColToRow[cell]!;
      const v1 = m1 * m2 >= (1 - m1) * (1 - m2) ? 2 : 1;
      const v2 = v1 === 2 ? 1 : 2;

      const m = this.trailTop;
      const ok1 = this.assign(cell, v1) && this.propagate();
      this.undoTo(m);
      if (this.aborted) return false;
      if (!ok1) {
        if (!this.assign(cell, v2) || !this.propagate()) return false;
        if (this.trailTop === this.N) return true;
        continue;
      }

      const ok2 = this.assign(cell, v2) && this.propagate();
      this.undoTo(m);
      if (this.aborted) return false;
      if (!ok2) {
        if (!this.assign(cell, v1) || !this.propagate()) return false;
        if (this.trailTop === this.N) return true;
      }
    }
    return true;
  }

  private exactSearchWithRestarts(totalConflictLimit: number, useWdeg = false): boolean {
    if (this.trailTop === this.N) return true;
    if (this.aborted) return false;

    const rem = this.N - this.trailTop;
    if (rem <= 650) {
      if (!this.probeRoot(16)) return false;
      if (this.trailTop === this.N) return true;
      if (this.aborted) return false;
    }

    const rootM = this.trailTop;
    let slice = 200;
    let spent = 0;
    while (spent < totalConflictLimit && !this.aborted) {
      const runLimit = Math.min(slice, totalConflictLimit - spent);
      const startC = this.conflicts;
      if (this.exactSearch(startC + runLimit, useWdeg || spent > 0)) return true;
      this.undoTo(rootM);
      if (this.aborted) return false;
      const used = this.conflicts - startC;
      if (used < runLimit) return false;
      spent += used;
      slice = slice < 1200 ? slice * 2 : 2400;
    }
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
        // Multi-subset reuse: if round 0 LNS lock hit a contradiction, try 3 lower-keepProb subsets reusing BP
        if (round === 0 && keepProb < 1.0 && rng && !this.aborted) {
          const r0Rounded = rounded.slice();
          const r0Agree = agree.slice();
          const r0Sat = sat.slice();
          const fallbackKps = [0.40, 0.30, 0.22];
          for (const fkp of fallbackKps) {
            if (this.aborted) break;
            this.undoTo(startMark);
            let fok = true;
            for (let r = 0; r < this.H && fok; r++) {
              if (!r0Sat[r]) continue;
              const off = r * this.W;
              for (let c = 0; c < this.W; c++) {
                if (!r0Sat[this.H + c]) continue;
                const cell = off + c;
                if (grid[cell] === 3 && r0Agree[cell] && rng.next() < fkp) {
                  if (!this.assign(cell, r0Rounded[cell]!)) {
                    fok = false;
                    break;
                  }
                }
              }
            }
            if (!fok || !this.propagate()) continue;
            if (this.trailTop === this.N) return true;
            if (this.trailTop === startMark) continue;
            if (this.tryIteratedAgreeLock(damping, 140, null, 0, 1.0)) return true;
          }
        }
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

  private llrBpUpdateLine(
    li: number,
    damping: number,
    beta: number,
    useExt: boolean,
    extScale: number
  ): number {
    const info = this.lines[li]!;
    if (this.lineUnk[li] === 0) return 0;
    const L = info.len;
    const k = info.k;
    const slack = info.slack;
    if (k === 0) return 0;

    const start = info.isRow ? info.index * this.W : info.index;
    const stride = info.isRow ? 1 : this.W;
    const inH = info.isRow ? this.msgColToRow : this.msgRowToCol;
    const outH = info.isRow ? this.msgRowToCol : this.msgColToRow;
    const hExt = this.hExt;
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
        let h = inH[p]!;
        if (useExt && extScale > 0) h += extScale * hExt[p]!;
        if (h > 10) h = 10;
        else if (h < -10) h = -10;
        const m = 1.0 / (1.0 + Math.exp(-h));
        w1[i] = m;
        w0[i] = 1.0 - m;
      }
    }

    const S = slack + 1;
    this.work += ((k * S * 7 + 2) / 5) | 0;
    if (this.work >= this.budget) {
      this.aborted = true;
      return 0;
    }

    const clues = info.clues;
    const minStart = info.minStart;
    const fwd = this.bpFwd;
    const bwd = this.bpBwd;
    const blockW = this.bpBlockW;

    const c0 = clues[0]!;
    let pref0 = 1.0;
    let maxV = 0.0;
    for (let d = 0; d <= slack; d++) {
      let bw = 1.0;
      for (let t = d; t < d + c0; t++) bw *= w1[t]!;
      blockW[d] = bw;
      const v = pref0 * bw;
      fwd[d] = v;
      if (v > maxV) maxV = v;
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
        let bw = 1.0;
        for (let t = s; t < s + cj; t++) bw *= w1[t]!;
        blockW[curOff + d] = bw;
        const v = acc * bw;
        fwd[curOff + d] = v;
        if (v > maxV) maxV = v;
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
      const curOff = j * S;
      const nextOff = (j + 1) * S;
      let acc = 0.0;
      maxV = 0.0;
      for (let d = slack; d >= 0; d--) {
        const g = msNext + d;
        const bw = bwd[nextOff + d]! * blockW[nextOff + d]!;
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
      for (let d = 0; d <= slack; d++) {
        const v = fwd[off + d]! * bwd[off + d]!;
        fwd[off + d] = v;
        Z += v;
      }
      if (Z <= 0) return 0;
      const invZ = 1.0 / Z;
      for (let d = 0; d <= slack; d++) {
        const pr = fwd[off + d]! * invZ;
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
        if (m1 < 1e-7) m1 = 1e-7;
        else if (m1 > 1 - 1e-7) m1 = 1 - 1e-7;
        const hMarg = Math.log(m1 / (1.0 - m1));
        let hIn = inH[p]!;
        if (useExt && extScale > 0) hIn += extScale * hExt[p]!;
        if (hIn > 10) hIn = 10;
        else if (hIn < -10) hIn = -10;
        let hCav = (hMarg - hIn) * beta;
        if (hCav > 9.0) hCav = 9.0;
        else if (hCav < -9.0) hCav = -9.0;
        const oldH = outH[p]!;
        const newH = damping * oldH + (1.0 - damping) * hCav;
        outH[p] = newH;
        const delta = Math.abs(newH - oldH);
        if (delta > maxDelta) maxDelta = delta;
      }
    }
    return maxDelta;
  }

  private projectLine(li: number, X: Float64Array, out: Uint8Array): boolean {
    const info = this.lines[li]!;
    const L = info.len;
    const k = info.k;
    const slack = info.slack;
    const start = info.isRow ? info.index * this.W : info.index;
    const stride = info.isRow ? 1 : this.W;
    const grid = this.grid;

    if (k === 0) {
      for (let i = 0, p = start; i < L; i++, p += stride) out[p] = 0;
      return true;
    }

    const prefCost = this.rrrPrefCost;
    const prefFill = this.prefFill;
    const prefEmpty = this.prefEmpty;
    prefCost[0] = 0;
    prefFill[0] = 0;
    prefEmpty[0] = 0;
    for (let i = 0, p = start; i < L; i++, p += stride) {
      const g = grid[p]!;
      prefCost[i + 1] = prefCost[i]! + (1.0 - 2.0 * X[p]!);
      prefFill[i + 1] = prefFill[i]! + (g === 2 ? 1 : 0);
      prefEmpty[i + 1] = prefEmpty[i]! + (g === 1 ? 1 : 0);
    }

    const S = slack + 1;
    this.work += k * S;
    if (this.work >= this.budget) {
      this.aborted = true;
      return false;
    }

    const INF = 1e18;
    const clues = info.clues;
    const minStart = info.minStart;
    const dp = this.bpFwd;
    const prevIdx = this.rrrPrevIdx;

    const c0 = clues[0]!;
    for (let d = 0; d <= slack; d++) {
      const e = d + c0;
      const valid =
        prefFill[d] === 0 && prefEmpty[e] === prefEmpty[d] && (e === L || grid[start + e * stride] !== 2);
      dp[d] = valid ? prefCost[e]! - prefCost[d]! : INF;
    }

    for (let j = 1; j < k; j++) {
      const cj = clues[j]!;
      const ms = minStart[j]!;
      const prevOff = (j - 1) * S;
      const curOff = j * S;
      let bestVal = INF;
      let bestD = -1;
      for (let d = 0; d <= slack; d++) {
        const s0 = ms + d;
        if (d > 0 && grid[start + (s0 - 1) * stride] === 2) {
          bestVal = INF;
          bestD = -1;
        }
        const pv = dp[prevOff + d]!;
        if (pv < bestVal) {
          bestVal = pv;
          bestD = d;
        }
        prevIdx[curOff + d] = bestD;
        const e = s0 + cj;
        if (bestVal < INF && prefEmpty[e] === prefEmpty[s0] && (e === L || grid[start + e * stride] !== 2)) {
          dp[curOff + d] = bestVal + (prefCost[e]! - prefCost[s0]!);
        } else {
          dp[curOff + d] = INF;
        }
      }
    }

    const lastOff = (k - 1) * S;
    const cLast = clues[k - 1]!;
    const msLast = minStart[k - 1]!;
    const totalFill = prefFill[L]!;
    let bestVal = INF;
    let curD = -1;
    for (let d = 0; d <= slack; d++) {
      const e = msLast + d + cLast;
      if (prefFill[e] === totalFill && dp[lastOff + d]! < bestVal) {
        bestVal = dp[lastOff + d]!;
        curD = d;
      }
    }
    if (curD < 0) return false;

    for (let i = 0, p = start; i < L; i++, p += stride) out[p] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const cj = clues[j]!;
      const s0 = minStart[j]! + curD;
      for (let t = s0; t < s0 + cj; t++) out[start + t * stride] = 1;
      if (j > 0) curD = prevIdx[j * S + curD]!;
    }
    return true;
  }

  private trySnapFromDiff(useWdeg = false): boolean {
    const W = this.W;
    const H = this.H;
    const N = this.N;
    const A = this.rrrA;
    const B = this.rrrB;
    const X = this.rrrX;
    const rBad = this.rBad;
    const cBad = this.cBad;
    rBad.fill(0);
    cBad.fill(0);
    for (let r = 0; r < H; r++) {
      const off = r * W;
      for (let c = 0; c < W; c++) {
        if (A[off + c] !== B[off + c]) {
          rBad[r] = 1;
          cBad[c] = 1;
        }
      }
    }
    const thrs = useWdeg ? [0.25, 0.33, 0.36] : [0.2, 0.25, 0.3, 0.35];
    let anyEntered = false;
    for (const thr of thrs) {
      if (this.aborted) break;
      const m = this.trailTop;
      let ok = true;
      for (let r = 0; r < H && ok; r++) {
        if (rBad[r]) continue;
        const off = r * W;
        for (let c = 0; c < W; c++) {
          if (cBad[c]) continue;
          const cell = off + c;
          if (this.grid[cell] === 3 && Math.abs(X[cell]! - 0.5) >= thr) {
            if (!this.assign(cell, A[cell] ? 2 : 1)) {
              ok = false;
              break;
            }
          }
        }
      }
      if (ok && this.propagate()) {
        const rem = N - this.trailTop;
        if (rem === 0) return true;
        if (rem <= 1200) {
          anyEntered = true;
          for (let i = 0; i < N; i++) {
            const p = X[i]! < 0.01 ? 0.01 : X[i]! > 0.99 ? 0.99 : X[i]!;
            this.msgRowToCol[i] = p;
            this.msgColToRow[i] = p;
          }
          this.lineW.fill(1.0);
          if (this.exactSearchWithRestarts(useWdeg ? 4800 : 2500, useWdeg)) return true;
        }
      }
      this.undoTo(m);
    }

    // Confidence-filtered fallback ONLY if all whole-line thresholds were skipped (rem > 1200)
    if (!anyEntered && !this.aborted) {
      const bucket = this.snapBucket;
      const counts = this.snapCount;
      counts.fill(0);
      let diffUnk = 0;
      for (let r = 0; r < H; r++) {
        const rb = rBad[r]!;
        const off = r * W;
        for (let c = 0; c < W; c++) {
          const cell = off + c;
          if (this.grid[cell] !== 3) {
            bucket[cell] = 255;
            continue;
          }
          if (A[cell] !== B[cell]) {
            bucket[cell] = 255;
            diffUnk++;
            continue;
          }
          const bads = rb + cBad[c]!;
          const conf = Math.abs(X[cell]! - 0.5);
          const bonus = bads === 0 ? 0.5 : bads === 1 ? 0.2 : 0.0;
          let b = ((conf + bonus) * 63) | 0;
          if (b < 0) b = 0;
          else if (b > 63) b = 63;
          bucket[cell] = b;
          counts[b]!++;
        }
      }
      let acc = diffUnk;
      let cutB = 0;
      while (cutB < 64 && acc < 350) {
        acc += counts[cutB]!;
        cutB++;
      }
      const m = this.trailTop;
      let ok = true;
      for (let cell = 0; cell < N; cell++) {
        const b = bucket[cell]!;
        if (b !== 255 && b >= cutB) {
          if (!this.assign(cell, A[cell] ? 2 : 1)) {
            ok = false;
            break;
          }
        }
      }
      if (ok && this.propagate()) {
        const rem = N - this.trailTop;
        if (rem === 0) return true;
        if (rem <= 550) {
          for (let i = 0; i < N; i++) {
            const p = X[i]! < 0.01 ? 0.01 : X[i]! > 0.99 ? 0.99 : X[i]!;
            this.msgRowToCol[i] = p;
            this.msgColToRow[i] = p;
          }
          this.lineW.fill(1.0);
          if (this.exactSearchWithRestarts(1600, true)) return true;
        }
      }
      this.undoTo(m);
    }
    return false;
  }

  // Linear-BP warm-started Kicked Douglas-Rachford (RRR) + Diff-Line Snap
  private tryLinearBP_RRR(
    bpIters: number,
    bpDamp: number,
    bpNoise: number,
    rrrIters: number,
    rrrBeta: number,
    kickMag: number,
    seed: number
  ): boolean {
    const startMark = this.trailTop;
    const N = this.N;
    const rng = new Rng(seed);
    this.initMessages(bpNoise > 0 ? rng : null, bpNoise);
    this.runBP(bpIters, bpDamp, bpNoise <= 0, 1e-4);
    if (this.aborted) {
      this.undoTo(startMark);
      return false;
    }

    const X = this.rrrX;
    const A = this.rrrA;
    const B = this.rrrB;
    const ref = this.rrrRef;
    for (let i = 0; i < N; i++) {
      if (this.grid[i] === 2) X[i] = 1.0;
      else if (this.grid[i] === 1) X[i] = 0.0;
      else {
        const m1 = this.msgRowToCol[i]!;
        const m2 = this.msgColToRow[i]!;
        const p = (m1 * m2) / (m1 * m2 + (1 - m1) * (1 - m2));
        X[i] = 0.5 + 0.7 * (p - 0.5) + (rng.next() - 0.5) * 0.06;
      }
    }

    let localBest = N;
    let stall = 0;
    let lastSnap = -50;
    for (let it = 1; it <= rrrIters && !this.aborted; it++) {
      for (let r = 0; r < this.H && !this.aborted; r++) this.projectLine(r, X, A);
      if (this.aborted) break;
      for (let i = 0; i < N; i++) ref[i] = 2.0 * A[i]! - X[i]!;
      for (let c = 0; c < this.W && !this.aborted; c++) this.projectLine(this.H + c, ref, B);
      if (this.aborted) break;

      let diff = 0;
      for (let i = 0; i < N; i++) {
        const d = B[i]! - A[i]!;
        if (d !== 0) {
          diff++;
          X[i]! += rrrBeta * d;
        }
      }
      if (diff === 0) {
        const m = this.trailTop;
        let ok = true;
        for (let i = 0; i < N; i++) {
          if (this.grid[i] === 3 && !this.assign(i, A[i] ? 2 : 1)) {
            ok = false;
            break;
          }
        }
        if (ok && this.propagate()) return true;
        this.undoTo(m);
      } else if (diff < localBest) {
        localBest = diff;
        stall = 0;
        if (diff <= 26 && it - lastSnap >= 25) {
          lastSnap = it;
          if (this.trySnapFromDiff(true)) return true;
        }
      } else if (kickMag > 0 && ++stall >= 60) {
        stall = 0;
        this.rBad.fill(0);
        this.cBad.fill(0);
        for (let r = 0; r < this.H; r++) {
          const off = r * this.W;
          for (let c = 0; c < this.W; c++) {
            if (A[off + c] !== B[off + c]) {
              this.rBad[r] = 1;
              this.cBad[c] = 1;
            }
          }
        }
        for (let r = 0; r < this.H; r++) {
          const off = r * this.W;
          for (let c = 0; c < this.W; c++) {
            if ((this.rBad[r] || this.cBad[c]) && this.grid[off + c] === 3) {
              X[off + c]! += (rng.next() - 0.5) * kickMag;
            }
          }
        }
      }
    }

    this.undoTo(startMark);
    return false;
  }

  // Log-Odds Reinforced BP warm-started Douglas-Rachford (RRR) + Diff-Line Snap
  private tryLLR_RRR(
    bpIters: number,
    bpDamp: number,
    bpBeta: number,
    gamma: number,
    bpNoise: number,
    rrrIters: number,
    rrrBeta: number,
    swapOrder: boolean,
    seed: number
  ): boolean {
    const startMark = this.trailTop;
    const N = this.N;
    const hR2C = this.msgRowToCol;
    const hC2R = this.msgColToRow;
    const hExt = this.hExt;
    const rng = new Rng(seed);

    if (bpNoise > 0) {
      for (let i = 0; i < N; i++) {
        hR2C[i] = (rng.next() - 0.5) * bpNoise;
        hC2R[i] = (rng.next() - 0.5) * bpNoise;
      }
    } else {
      hR2C.fill(0);
      hC2R.fill(0);
    }
    hExt.fill(0);

    const useExt = gamma > 0;
    for (let it = 0; it < bpIters && !this.aborted; it++) {
      const d = bpNoise === 0 && it === 0 ? 0.0 : bpDamp;
      const extScale = useExt && it >= 15 ? Math.min(1.0, (it - 15) * gamma) : 0;
      for (let r = 0; r < this.H && !this.aborted; r++) {
        this.llrBpUpdateLine(r, d, bpBeta, useExt, extScale);
      }
      for (let c = 0; c < this.W && !this.aborted; c++) {
        this.llrBpUpdateLine(this.H + c, d, bpBeta, useExt, extScale);
      }
      if (useExt && it >= 15) {
        for (let i = 0; i < N; i++) {
          if (this.grid[i] !== 3) continue;
          let b = hR2C[i]! + hC2R[i]! + extScale * hExt[i]!;
          if (b > 6) b = 6;
          else if (b < -6) b = -6;
          hExt[i] = 0.9 * hExt[i]! + 0.1 * b;
        }
      }
    }
    if (this.aborted) {
      this.undoTo(startMark);
      return false;
    }

    const X = this.rrrX;
    const A = this.rrrA;
    const B = this.rrrB;
    const ref = this.rrrRef;
    for (let i = 0; i < N; i++) {
      if (this.grid[i] === 2) X[i] = 1.0;
      else if (this.grid[i] === 1) X[i] = 0.0;
      else {
        let h = 0.25 * (hR2C[i]! + hC2R[i]!);
        if (h > 6) h = 6;
        else if (h < -6) h = -6;
        const p = 1.0 / (1.0 + Math.exp(-h));
        X[i] = 0.5 + 0.7 * (p - 0.5) + (rng.next() - 0.5) * 0.06;
      }
    }

    let localBest = N;
    let lastSnap = -50;
    for (let it = 1; it <= rrrIters && !this.aborted; it++) {
      if (!swapOrder) {
        for (let r = 0; r < this.H && !this.aborted; r++) this.projectLine(r, X, A);
        if (this.aborted) break;
        for (let i = 0; i < N; i++) ref[i] = 2.0 * A[i]! - X[i]!;
        for (let c = 0; c < this.W && !this.aborted; c++) this.projectLine(this.H + c, ref, B);
      } else {
        for (let c = 0; c < this.W && !this.aborted; c++) this.projectLine(this.H + c, X, A);
        if (this.aborted) break;
        for (let i = 0; i < N; i++) ref[i] = 2.0 * A[i]! - X[i]!;
        for (let r = 0; r < this.H && !this.aborted; r++) this.projectLine(r, ref, B);
      }
      if (this.aborted) break;

      let diff = 0;
      for (let i = 0; i < N; i++) {
        const d = B[i]! - A[i]!;
        if (d !== 0) {
          diff++;
          X[i]! += rrrBeta * d;
        }
      }
      if (diff === 0) {
        const m = this.trailTop;
        let ok = true;
        for (let i = 0; i < N; i++) {
          if (this.grid[i] === 3 && !this.assign(i, A[i] ? 2 : 1)) {
            ok = false;
            break;
          }
        }
        if (ok && this.propagate()) return true;
        this.undoTo(m);
      } else if (diff <= 36 && diff < localBest && it - lastSnap >= 25) {
        localBest = diff;
        lastSnap = it;
        if (this.trySnapFromDiff(false)) return true;
      }
    }

    this.undoTo(startMark);
    return false;
  }

  // BP-guided shallow branching on uncertain cells in unsatisfied lines
  private tryBranchBP(depth: number, maxDepth: number, damping: number, bpIters: number): boolean {
    if (this.aborted) return false;
    if (this.trailTop === this.N) return true;
    if (this.N - this.trailTop <= 250) {
      return this.exactSearch(this.conflicts + 4000);
    }

    this.runBP(depth === 0 ? 140 : bpIters, damping, depth === 0, 1e-4);
    if (this.aborted) return false;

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
    if (satCount >= this.numLines * 0.5) {
      const m = this.trailTop;
      let ok = true;
      for (let r = 0; r < this.H && ok; r++) {
        if (!sat[r]) continue;
        const off = r * this.W;
        for (let c = 0; c < this.W; c++) {
          if (!sat[this.H + c]) continue;
          const cell = off + c;
          if (grid[cell] === 3 && agree[cell]) {
            if (!this.assign(cell, rounded[cell]!)) {
              ok = false;
              break;
            }
          }
        }
      }
      if (ok && this.propagate()) {
        const rem = this.N - this.trailTop;
        if (rem === 0) return true;
        if (rem <= 900 && this.exactSearch(this.conflicts + 2500)) return true;
      }
      this.undoTo(m);
    }

    if (depth >= maxDepth || this.aborted) return false;

    let bestCell = -1;
    let bestScore = -1e9;
    let prefVal = 2;
    for (let r = 0; r < this.H; r++) {
      const off = r * this.W;
      const rUnsat = sat[r] ? 0 : 1;
      for (let c = 0; c < this.W; c++) {
        const cell = off + c;
        if (grid[cell] !== 3) continue;
        const cUnsat = sat[this.H + c] ? 0 : 1;
        const m1 = r2c[cell]!;
        const m2 = c2r[cell]!;
        const p1 = m1 * m2;
        const p0 = (1 - m1) * (1 - m2);
        const p = p1 / (p1 + p0);
        const sc = (rUnsat + cUnsat) * 10 + (0.5 - Math.abs(p - 0.5)) * 4 + Math.abs(m1 - m2);
        if (sc > bestScore) {
          bestScore = sc;
          bestCell = cell;
          prefVal = p >= 0.5 ? 2 : 1;
        }
      }
    }
    if (bestCell < 0) return false;

    const savedR = r2c.slice();
    const savedC = c2r.slice();
    const mark = this.trailTop;
    if (this.assign(bestCell, prefVal) && this.propagate()) {
      if (this.tryBranchBP(depth + 1, maxDepth, damping, bpIters)) return true;
    }
    this.undoTo(mark);
    if (this.aborted) return false;

    r2c.set(savedR);
    c2r.set(savedC);
    if (this.assign(bestCell, prefVal === 2 ? 1 : 2) && this.propagate()) {
      if (this.tryBranchBP(depth + 1, maxDepth, damping, bpIters)) return true;
    }
    this.undoTo(mark);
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

    // Stage 1: Fast Iterated Agree-Lock BP (solves ~95% of 40-70 puzzles in 50-300ms)
    const fastDamps = [0.5, 0.7];
    for (const d of fastDamps) {
      if (this.aborted) break;
      if (this.tryIteratedAgreeLock(d, 220, null, 0, 1.0)) {
        this.solved = true;
        return true;
      }
    }
    return false;
  }

  private runWithCap(cap: number, globalEnd: number, fn: () => boolean): boolean {
    if (this.work >= globalEnd) {
      this.aborted = true;
      return false;
    }
    const prevBudget = this.budget;
    const target = this.work + cap;
    this.budget = target < globalEnd ? target : globalEnd;
    this.aborted = false;
    const ok = fn();
    this.budget = prevBudget;
    this.aborted = this.work >= globalEnd;
    if (!ok) this.undoTo(this.rootMark);
    return ok;
  }

  solvePass2Stage(stage: number, extraBudget: number): boolean {
    if (this.solved || extraBudget <= 0) return this.solved;
    const globalEnd = this.work + extraBudget;
    this.budget = globalEnd;
    this.aborted = false;
    this.undoTo(this.rootMark);

    let ok = false;
    if (stage === 0) {
      // Stage 0: High-damping Agree-Lock
      ok = this.runWithCap(16_000_000, globalEnd, () => this.tryIteratedAgreeLock(0.85, 350, null, 0, 1.0));
    } else if (stage === 1) {
      // Stage 1: Linear-BP -> Kicked RRR + dom/wdeg DiffSnap (high ROI)
      ok = this.runWithCap(42_000_000, globalEnd, () => this.tryLinearBP_RRR(150, 0.72, 0.15, 360, 0.4, 0.35, 11));
    } else if (stage === 2) {
      // Stage 2: Randomized LNS Agree-Lock
      ok = this.runWithCap(35_000_000, globalEnd, () =>
        this.tryIteratedAgreeLock(0.6, 220, new Rng(0x9e3779b9 ^ 0x85ebca6b), 0.1, 0.5)
      );
    } else if (stage === 3) {
      // Stage 3: BP-guided shallow branching (before multi-restart RRR so Tier-3 puzzles don't starve)
      ok = this.runWithCap(70_000_000, globalEnd, () => {
        this.initMessages(null, 0);
        return this.tryBranchBP(0, 3, 0.65, 70);
      });
    } else if (stage >= 4 && stage <= 6) {
      // Stages 4-6: Multi-Restart LLR-RBP -> RRR + Diff-Line Snap (params unchanged; cap x1.4 compensated)
      const rrrCfgs: [number, number, number, number, number, number, boolean, number][] = [
        [0.75, 0.90, 0.003, 0.5, 360, 0.50, false, 202],
        [0.70, 1.00, 0.004, 0.5, 360, 0.25, false, 303],
        [0.80, 0.95, 0.002, 0.5, 360, 0.42, true, 404],
      ];
      const [bpD, bpB, gam, noise, rrrIt, rrrB, swap, seed] = rrrCfgs[stage - 4]!;
      ok = this.runWithCap(33_600_000, globalEnd, () =>
        this.tryLLR_RRR(120, bpD, bpB, gam, noise, rrrIt, rrrB, swap, seed)
      );
    } else if (stage >= 7 && stage <= 11) {
      // Stages 7-11: Diverse randomized multi-subset LNS Agree-Lock
      const r = stage - 7;
      const lnsDamps = [0.7, 0.8, 0.65, 0.5, 0.55];
      const idx = (r + 1) * 2;
      const d = lnsDamps[r]!;
      const rng = new Rng(0x9e3779b9 ^ ((idx + 1) * 0x85ebca6b));
      const noise = 0.1 + (idx % 5) * 0.12;
      const kp = 0.5 + (idx % 3) * 0.15;
      ok = this.runWithCap(18_000_000, globalEnd, () => this.tryIteratedAgreeLock(d, 220, rng, noise, kp));
    } else if (stage === 12) {
      // Stage 12: Deeper BP-guided branching (depth 4)
      ok = this.runWithCap(75_000_000, globalEnd, () => {
        this.initMessages(null, 0);
        return this.tryBranchBP(0, 4, 0.65, 50);
      });
    } else if (stage === 13) {
      // Stage 13: Low-keepProb Multi-Subset LNS Agree-Lock
      ok = this.runWithCap(25_000_000, globalEnd, () =>
        this.tryIteratedAgreeLock(0.75, 220, new Rng(111), 0.15, 0.45)
      );
    } else {
      // Stages 14+: v3 Phase 1 ROI-allocated tail (multi-seed LNS, short-range LLR-RRR, BranchBP d=4/5, short Lin-RRR)
      const tail = PASS2_TAIL[stage - 14];
      if (tail) {
        if (tail.kind === 0) {
          // Multi-seed / multi-kp LNS Agree-Lock
          const k = tail.idx;
          const d = TAIL_LNS_DAMPS[k % TAIL_LNS_DAMPS.length]!;
          const kp = TAIL_LNS_KPS[k % TAIL_LNS_KPS.length]!;
          const noise = TAIL_LNS_NOISES[k % TAIL_LNS_NOISES.length]!;
          const seed = (0x1234567 ^ ((k + 17) * 0x9e3779b1)) | 0;
          ok = this.runWithCap(tail.cap, globalEnd, () =>
            this.tryIteratedAgreeLock(d, 220, new Rng(seed), noise, kp)
          );
        } else if (tail.kind === 1) {
          // Short-range LLR-RBP -> RRR (45-60 iters, avoids post-explosion waste)
          const k = tail.idx;
          const [bpD, bpB, gam, noise, rrrB, swap] = TAIL_LLR_CFGS[k % TAIL_LLR_CFGS.length]!;
          const seed = 1001 + k * 97;
          ok = this.runWithCap(tail.cap, globalEnd, () =>
            this.tryLLR_RRR(120, bpD, bpB, gam, noise, tail.rrrIt, rrrB, swap, seed)
          );
        } else if (tail.kind === 2) {
          // Expanded BranchBP d=4 and d=5 seats
          const k = tail.idx;
          const [md, damp, bpIt, noise] = TAIL_BRANCH_CFGS[k % TAIL_BRANCH_CFGS.length]!;
          const seed = 9001 + k * 173;
          ok = this.runWithCap(tail.cap, globalEnd, () => {
            this.initMessages(noise > 0 ? new Rng(seed) : null, noise);
            return this.tryBranchBP(0, md, damp, bpIt);
          });
        } else {
          // Short-range Linear-BP -> Kicked RRR
          const k = tail.idx;
          const [bpD, bpN, rrrB, kick] = TAIL_LIN_CFGS[k % TAIL_LIN_CFGS.length]!;
          const seed = 5003 + k * 131;
          ok = this.runWithCap(tail.cap, globalEnd, () =>
            this.tryLinearBP_RRR(150, bpD, bpN, tail.rrrIt, rrrB, kick, seed)
          );
        }
      }
    }

    if (ok) this.solved = true;
    return ok;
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

const TAIL_LNS_DAMPS = [0.65, 0.72, 0.78, 0.58, 0.82, 0.60, 0.70, 0.75];
const TAIL_LNS_KPS = [0.40, 0.55, 0.35, 0.65, 0.45, 0.50, 0.30, 0.60];
const TAIL_LNS_NOISES = [0.18, 0.28, 0.12, 0.36, 0.22, 0.42, 0.15, 0.32];

// [bpDamp, bpBeta, gamma, bpNoise, rrrBeta, swapOrder]
const TAIL_LLR_CFGS: [number, number, number, number, number, boolean][] = [
  [0.72, 0.92, 0.003, 0.40, 0.45, false],
  [0.78, 0.98, 0.002, 0.60, 0.30, true],
  [0.68, 0.88, 0.004, 0.50, 0.38, false],
  [0.82, 0.95, 0.0025, 0.45, 0.55, true],
  [0.74, 1.02, 0.0035, 0.55, 0.22, false],
  [0.76, 0.90, 0.0015, 0.35, 0.48, true],
  [0.70, 0.96, 0.003, 0.65, 0.35, false],
  [0.80, 0.85, 0.004, 0.50, 0.40, true],
];

// [maxDepth, damping, bpIters, noise]
const TAIL_BRANCH_CFGS: [number, number, number, number][] = [
  [4, 0.70, 55, 0.04],
  [4, 0.60, 55, 0.08],
  [4, 0.75, 50, 0.06],
  [5, 0.65, 40, 0.00],
  [5, 0.70, 40, 0.05],
  [5, 0.60, 40, 0.10],
  [5, 0.75, 40, 0.08],
  [4, 0.68, 55, 0.10],
  [4, 0.72, 55, 0.12],
  [5, 0.62, 40, 0.06],
  [5, 0.68, 40, 0.12],
];

// [bpDamp, bpNoise, rrrBeta, kickMag]
const TAIL_LIN_CFGS: [number, number, number, number][] = [
  [0.68, 0.20, 0.35, 0.30],
  [0.76, 0.12, 0.45, 0.40],
  [0.64, 0.25, 0.30, 0.35],
  [0.78, 0.18, 0.50, 0.25],
];

interface TailStage {
  kind: number; // 0=LNS, 1=short LLR-RRR, 2=BranchBP d=4/5, 3=short Lin-RRR
  idx: number;
  cap: number;
  rrrIt: number;
}

const PASS2_TAIL: TailStage[] = (() => {
  const list: TailStage[] = [];
  let lns = 0;
  let llr = 0;
  let br = 0;
  let lin = 0;
  const pushLns = (n: number, cap: number) => {
    for (let i = 0; i < n; i++) list.push({ kind: 0, idx: lns++, cap, rrrIt: 0 });
  };
  const pushLlr = (n: number, cap: number, rrrIt: number) => {
    for (let i = 0; i < n; i++) list.push({ kind: 1, idx: llr++, cap, rrrIt });
  };
  const pushBr = (caps: number[]) => {
    for (const cap of caps) list.push({ kind: 2, idx: br++, cap, rrrIt: 0 });
  };
  const pushLin = (n: number, cap: number, rrrIt: number) => {
    for (let i = 0; i < n; i++) list.push({ kind: 3, idx: lin++, cap, rrrIt });
  };

  // Wave 1 (~310M actual): 4 LNS + 6 short LLR-RRR (50 iters, ~9-10M typical, 30M safety cap for DiffSnap) + 2 BranchBP d=4
  pushLns(4, 20_000_000);
  pushLlr(6, 30_000_000, 50);
  pushBr([85_000_000, 85_000_000]);

  // Wave 2 (~620M actual): 6 LNS + 6 short LLR-RRR (55 iters) + 1 BranchBP d=4 + 3 BranchBP d=5
  pushLns(6, 20_000_000);
  pushLlr(6, 30_000_000, 55);
  pushBr([95_000_000, 135_000_000, 135_000_000, 135_000_000]);

  // Wave 3 (~410M actual): 6 LNS + 8 short LLR-RRR (55 iters) + 2 short Lin-RRR (60 iters) + 1 BranchBP d=5
  pushLns(6, 20_000_000);
  pushLlr(8, 30_000_000, 55);
  pushLin(2, 18_000_000, 60);
  pushBr([135_000_000]);

  // Wave 4 (~680M actual, fills >2.0B single-puzzle capacity): 8 LNS + 10 short LLR-RRR + 2 d=4 + 2 d=5
  pushLns(8, 20_000_000);
  pushLlr(10, 30_000_000, 55);
  pushBr([90_000_000, 90_000_000, 135_000_000, 135_000_000]);

  return list;
})();

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();

const solvers: { id: string; solver: NonogramSolver }[] = [];
let totalWork = 0;
const GLOBAL_BUDGET = 1_500_000_000;
const P1_GLOBAL_CAP = Math.floor(GLOBAL_BUDGET * 0.35);

// Pass 1a: Parse and initialize all puzzles (exact line propagation)
for (const id of ids) {
  const raw = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const { W, H, rows, cols } = parsePuzzle(raw);
  const solver = new NonogramSolver(W, H, rows, cols);
  solver.init();
  totalWork += solver.work;
  solvers.push({ id, solver });
}

// Pass 1b: Fast-solve all unsolved puzzles (smaller N first, globally capped at 35% GLOBAL_BUDGET)
const p1Order = solvers
  .filter((x) => !x.solver.solved)
  .sort((a, b) => a.solver.N - b.solver.N || (a.id < b.id ? -1 : 1));
for (const { solver } of p1Order) {
  const p1Rem = Math.min(P1_GLOBAL_CAP, GLOBAL_BUDGET) - totalWork;
  if (p1Rem <= 0) break;
  const p1Max = solver.N <= 1000 ? 5_000_000 : solver.N <= 2500 ? 18_000_000 : 45_000_000;
  const p1Budget = p1Max < p1Rem ? p1Max : p1Rem;
  const before = solver.work;
  solver.solvePass1(p1Budget);
  totalWork += solver.work - before;
}

// Pass 2: Staged round-robin sharing of remaining global budget (smaller N first, immediate budget reflow)
let remBudget = GLOBAL_BUDGET - totalWork;
const NUM_P2_STAGES = 14 + PASS2_TAIL.length;
for (let stage = 0; stage < NUM_P2_STAGES && remBudget > 0; stage++) {
  const active = solvers
    .filter((x) => !x.solver.solved)
    .sort((a, b) => a.solver.N - b.solver.N || (a.id < b.id ? -1 : 1));
  if (active.length === 0) break;
  for (let i = 0; i < active.length && remBudget > 0; i++) {
    const share = Math.floor(remBudget / (active.length - i));
    const entry = active[i]!;
    const before = entry.solver.work;
    entry.solver.solvePass2Stage(stage, share);
    remBudget -= entry.solver.work - before;
  }
}

for (const { id, solver } of solvers) {
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), solver.formatOutput());
}
