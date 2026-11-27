// Fast drop-in for makefun-diff 1.0.0 (make.fun's own line diff, MIT, derived from jsdiff 9.0.0).
// run(input) returns exactly makefun-diff's patch string for { old, new } — same edit script, same
// patch format — but computed faster. Speed comes from the implementation only; the algorithm and its
// tie-breaking are the reference's, reproduced step for step:
//
//   Lines: a text is cut after every "\n" (the only separator); a last line with no "\n" is a line too.
//   Two lines are equal only when they are the same code units, newline or its absence included.
//   The common prefix of lines is kept, then the common suffix of the lines left. Between them Myers's
//   greedy search runs from the first lines: for d = 0, 1, 2, ... and each diagonal k = x - y from -d to
//   d in steps of 2, the furthest point a path of d edits reaches on k is either one old line past the
//   furthest (d-1)-point on diagonal k - 1 (a deletion) or one new line past the furthest (d-1)-point on
//   diagonal k + 1 (an insertion), whichever lies further into the old text, and the deletion when both
//   reach the same point; a move past the end of either text is no candidate, no edge diagonal is pruned,
//   and from that point the path keeps every line equal in both texts as far as it goes. The first path
//   to reach the ends of both texts is the edit script.
//
// What is faster here, and why it cannot change the answer:
//   1. Every distinct line is hashed once to a small integer id (one Map shared by both texts), so the
//      search compares integers in typed arrays instead of re-comparing strings.
//   2. The search keeps, per depth d, one Int32Array V_d of the furthest x reached on each diagonal
//      (compact index i = (k + d) / 2, so V_d has d + 1 entries), instead of one heap object per
//      path step carrying a linked list of components.
//      The choice at (d, k) is recomputed from V_{d-1} with the reference's own validity checks and
//      tie-break, so the path found is the reference's path; backtracking from the solution through the
//      stored V arrays rebuilds exactly its runs (a snake's length is the gap between a step's start and
//      its stored end, never a walk back over possibly-equal lines).
//   3. The patch is built by pushing the op and the line as separate pieces and joining once, instead
//      of concatenating a fresh string per covered line.

/** Run kinds in an edit script, in order. */
const KEEP = 0;
const DELETE = 1;
const INSERT = 2;

/**
 * A text's lines as integer ids. Two maps share one id space (the next id is always the two maps'
 * sizes added): `nlMap` keys the lines that end with "\n" by the line without it, `bareMap` keys the
 * one bare last line, if any, by itself — so a bare line never shares an id with a line ending in
 * "\n", and equal lines share an id across both texts. `parts` gets text.split('\n'); a line's
 * string is parts[i] + "\n" for i before the last part, parts[last] for a bare last line. Returns
 * the ids; no per-line string is built here, only the split's own parts.
 */
function tokenizeIds(text, nlMap, bareMap) {
  const parts = text.split('\n');
  const last = parts.length - 1;
  const count = last + (parts[last] !== '' ? 1 : 0);
  const ids = new Int32Array(count);
  for (let i = 0; i < last; i++) {
    const s = parts[i];
    let id = nlMap.get(s);
    if (id === undefined) {
      id = nlMap.size + bareMap.size;
      nlMap.set(s, id);
    }
    ids[i] = id;
  }
  if (parts[last] !== '') {
    const s = parts[last];
    let id = bareMap.get(s);
    if (id === undefined) {
      id = nlMap.size + bareMap.size;
      bareMap.set(s, id);
    }
    ids[last] = id;
  }
  return { ids, parts };
}

/**
 * The runs of the edit script of A into B: [{ kind, count }] in order, kinds KEEP/DELETE/INSERT.
 * Positions are counts consumed (x old lines, y new lines). V_d is one Int32Array of d + 1 entries,
 * compact index i = (k + d) / 2 for diagonal k = 2i - d; a stored value of -1 is a diagonal no path
 * reached, every other value the furthest x a path of that depth reached on that diagonal, after
 * following its run of equal lines to the end.
 */
function myersRuns(A, B) {
  const N = A.length;
  const M = B.length;
  const Vs = [];
  // Depth 0: the initial run of equal lines from the start.
  let x = 0;
  let y = 0;
  while (x < N && y < M && A[x] === B[y]) {
    x++;
    y++;
  }
  const v0 = new Int32Array(1);
  v0[0] = x;
  Vs.push(v0);
  if (x >= N && y >= M) return x > 0 ? [{ kind: KEEP, count: x }] : [];
  let dStar = -1;
  let kStar = 0;
  for (let d = 1; d <= N + M; d++) {
    const prev = Vs[d - 1];
    const cur = new Int32Array(d + 1);
    cur.fill(-1);
    let found = false;
    // Diagonal k = 2i - d, i = 0..d. The deletion's parent is diagonal k - 1 (prev index i - 1),
    // the insertion's is k + 1 (index i). The two edge diagonals have one parent each; the interior
    // loop below runs with both parents in range.
    for (let i = 0; i <= d; i++) {
      const k = 2 * i - d;
      let xd = -1;
      let xi = -1;
      if (i > 0) {
        const v = prev[i - 1];
        if (v >= 0 && v < N) xd = v;
      }
      if (i < d) {
        const v = prev[i];
        if (v >= 0 && v - k <= M) xi = v;
      }
      if (xd < 0 && xi < 0) continue;
      // The candidate further into the old text, and the deletion when both reach one point:
      // the deletion's x is xd + 1, the insertion's is xi.
      let xc;
      if (xd >= 0 && (xi < 0 || xd + 1 >= xi)) xc = xd + 1;
      else xc = xi;
      let yc = xc - k;
      while (xc < N && yc < M && A[xc] === B[yc]) {
        xc++;
        yc++;
      }
      cur[i] = xc;
      if (xc >= N && yc >= M) {
        dStar = d;
        kStar = k;
        found = true;
        break;
      }
    }
    Vs.push(cur);
    if (found) break;
  }
  // Backtrack from the solution: at each depth the choice is recomputed from V_{d-1} exactly as the
  // forward pass computed it, so the parent is the path the forward pass extended.
  const rev = [];
  let d = dStar;
  let k = kStar;
  x = Vs[dStar][(kStar + dStar) / 2];
  while (d > 0) {
    const prev = Vs[d - 1];
    const i = (k + d) / 2;
    let xd = -1;
    let xi = -1;
    if (i >= 1) {
      const v = prev[i - 1];
      if (v >= 0 && v < N) xd = v;
    }
    if (i <= d - 1) {
      const v = prev[i];
      if (v >= 0 && v - k <= M) xi = v;
    }
    if (xd >= 0 && (xi < 0 || xd + 1 >= xi)) {
      const snake = x - (xd + 1);
      if (snake > 0) rev.push({ kind: KEEP, count: snake });
      rev.push({ kind: DELETE, count: 1 });
      x = xd;
      k = k - 1;
    } else {
      const snake = x - xi;
      if (snake > 0) rev.push({ kind: KEEP, count: snake });
      rev.push({ kind: INSERT, count: 1 });
      x = xi;
      k = k + 1;
    }
    d--;
  }
  if (x > 0) rev.push({ kind: KEEP, count: x });
  // Reverse, merging runs of one kind (edits the reference's own path merges the same way).
  const runs = [];
  for (let i = rev.length - 1; i >= 0; i--) {
    const r = rev[i];
    const last = runs[runs.length - 1];
    if (last !== undefined && last.kind === r.kind) last.count += r.count;
    else runs.push({ kind: r.kind, count: r.count });
  }
  return runs;
}

// ---------------------------------------------------------------- the patch

/** One covered line pushed as pieces: its op, the line, and "%" on a line of its own when it had none. */
function pushWritten(out, op, parts, i) {
  out.push(op);
  if (i < parts.length - 1) out.push(parts[i] + '\n');
  else {
    out.push(parts[i]);
    out.push('\n%\n');
  }
}

/** make.fun's own patch of input.old into input.new. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const nlMap = new Map();
  const bareMap = new Map();
  const ta = tokenizeIds(input.old, nlMap, bareMap);
  const tb = tokenizeIds(input.new, nlMap, bareMap);
  const a = ta.ids;
  const b = tb.ids;
  const aParts = ta.parts;
  const bParts = tb.parts;
  const n = a.length;
  const m = b.length;
  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  while (prefix < n && prefix < m && a[prefix] === b[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && a[n - 1 - suffix] === b[m - 1 - suffix]) suffix++;
  const runs = [];
  if (prefix > 0) runs.push({ kind: KEEP, count: prefix });
  runs.push(...myersRuns(a.subarray(prefix, n - suffix), b.subarray(prefix, m - suffix)));
  if (suffix > 0) runs.push({ kind: KEEP, count: suffix });

  // The change runs: each a stretch of deletions and insertions between two kept lines, at old line o
  // and new line p.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (const r of runs) {
    if (r.kind === KEEP) {
      o += r.count;
      p += r.count;
      continue;
    }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (r.kind === DELETE) {
      c.dels += r.count;
      o += r.count;
      deleted += r.count;
    } else {
      c.ins += r.count;
      p += r.count;
      inserted += r.count;
    }
  }

  // The hunks: change runs at most 2 * 3 kept lines apart share one.
  const hunks = [];
  for (const c of changes) {
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 6) h.push(c);
    else hunks.push([c]);
  }
  const out = [`makefun-diff/1 old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - 3);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(3, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      for (; at < c.o; at++) pushWritten(out, '=', aParts, at);
      for (let i = 0; i < c.dels; i++) pushWritten(out, '-', aParts, c.o + i);
      for (let i = 0; i < c.ins; i++) pushWritten(out, '+', bParts, c.p + i);
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) pushWritten(out, '=', aParts, at);
  }
  return out.join('');
}
