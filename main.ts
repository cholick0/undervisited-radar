// Undervisited Radar: rank the Roblox games under 25,000 visits that are most
// likely to pass 100,000 visits within 30 days of the snapshot.
//
// Approach: a small blended forecaster fitted on the kit's 12 practice
// snapshots (2,325 eligible games, 68 breakouts).
//
//   1. Features per game describe the level it has reached, how fast and how
//      steadily it is growing, whether its recent history is a one-day spike
//      that is already fading, how new it is, and its staying power as shown
//      by the favorites share and the average session length. Mechanistic
//      projections extrapolate the robust current level under the recent
//      growth rate for 10 or 30 days (and under a quality-adjusted
//      persistence horizon) and compare the result with the visits still
//      needed to reach 100,000.
//   2. A logistic model scores breakout probability directly; a ridge model
//      predicts log visits over the next 30 days, turned into a second
//      probability through the log ratio of predicted visits to visits
//      needed. The two are blended evenly on the logit scale.
//   3. The platform drift (median week-over-week change of established
//      games) tells quiet weeks from viral ones and weeks where nothing
//      broke out. The pick list grows while the next game's probability
//      beats the running expected score, with the expected breakout count
//      estimated per drift band; a strongly negative drift with only weak
//      candidates yields the empty list that a nothing-broke-out week needs.
//
// The program is deterministic (no randomness, ties broken by game id),
// offline, and runs in a few milliseconds per snapshot.
//
// Local run:
//   mkdir -p out && MAKEFUN_INPUT_DIR=<dir with .in files> MAKEFUN_OUTPUT_DIR=out node main.ts
// In the grader each run mounts one case at /input/<id>.in and expects
// /output/<id>.out; the MAKEFUN_*_DIR variables name those mounts.

import { mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Fitted weights (standardized features; order documented in gameFeatures).
const LOG_W = [-5.748929148199287, 0.1638499513422459, 0.3269617073079165, 0.12297878576715802, 0.12522425130173942, 0.23902396238406237, -0.5545193898568566, 0.26808480178047495, 0.2580646763164257, 0.27506684109369306, -0.1404744294423369, 0.22941746817827466, -0.1324325782920303, -0.23447291857363498, 0.19150399345373806, 0.08076492891154202, 0.11069013155057415, -0.44135277041989346, -0.023248855651862205, 0.034103151155724466, -0.15799024026513592, 0.5914176927955258, -0.04086921369346665, 0.0763109599854054, 0.21793016282135502, 0.030750949320205598, -0.19607549920278133, 0.13550869331540089, 0.0701957220640144, 0.06038408545707888, 0.26538120031163986, 0.2758934622962794, 0.41659584570688374, 0.8683931154452662, 0.12165768405887009, -0.21876457098700228];
const LOG_MU = [-2.6451606691189244, -2.7657103092348634, -2.7969340285708695, 0.013916614602193124, 0.06447246580153465, 0.012801177513932324, 4.690817315552601, -3.0986001298944315, -0.025014173001005443, -0.038297278617530836, -0.37085391191092243, 0.5388522572207446, 0.09161290322580645, -0.13191261962030087, 0.14365591397849461, 0.06276011209681143, 0.0030731542346384188, -0.00013195293689371166, 0.8405015657031601, 3.5727746340272803, -0.0033013586411923387, 0.016907167457106843, 0.016126959790784535, 11.931612903225806, 8.06029058782559, 0.943448920005836, 0.5044638937222886, 0.8147508836109241, -0.001344295535841991, -2.7260183861798155, 0.0003177779627345632, -0.08420712865946785, -0.3916112960144616, -2.447256642538051, 0.5266845431545842];
const LOG_SD = [1.1833363403531214, 0.9417875814190464, 0.858969403602776, 0.10624816870491037, 3.3721275634695576, 0.11828556209598759, 1.5001887088204213, 0.563350380726737, 0.6200913314377864, 0.3526135712269423, 1.4454678797953961, 0.8011787192723697, 0.2884787326447887, 0.5084039724433942, 0.35074049147124814, 0.21127224958373797, 0.03551247475565174, 0.06540250637758438, 2.091065248952736, 1.5817431155028097, 0.13204065188701766, 0.07178691885342209, 0.8895419233208748, 4.0277599340967605, 1.3149902098839394, 0.2664899295917856, 0.20984676125462792, 2.027141165342722, 0.10887077995802305, 1.026432369678759, 1.1103224430267378, 0.3241913051844856, 1.0150074165222993, 1.2758273244612792, 0.68212926494389];
const RIDGE_W = [8.110303020556342, 0.1455151352713548, -0.08513651553670915, -0.206969199530838, 0.049410269658552906, 0.3233480362078943, -0.1883194784654567, 1.3812721132454633, 0.008239574895087125, 0.06764730968203332, -0.009243591551488706, 0.05106520846785197, -0.06404809734251131, -0.019979995457528592, 0.13011059436162925, 0.27868349526582603, 0.011622476164647873, -0.04556981421298234, 0.05346666815469788, -0.15169998281887812, -0.056489363504575146, 0.16214901786263955, 0.033767809110223757, 0.08742581693775356, 0.13768620636579637, -0.020853259218985728, -0.028498301894931043, 0.0534884812886146, -0.04854211972807231, -0.015664611224854578, 0.26649247177814034, 0.03363102630339281, 0.0645030199426091, 0.06279024500120414, -0.037813233614269665, -0.011567668532072624];
const RIDGE_MU = [-2.6451606691189244, -2.7657103092348634, -2.7969340285708695, 0.013916614602193124, 0.06447246580153465, 0.012801177513932324, 4.690817315552601, -3.0986001298944315, -0.025014173001005443, -0.038297278617530836, -0.37085391191092243, 0.5388522572207446, 0.09161290322580645, -0.13191261962030087, 0.14365591397849461, 0.06276011209681143, 0.0030731542346384188, -0.00013195293689371166, 0.8405015657031601, 3.5727746340272803, -0.0033013586411923387, 0.016907167457106843, 0.016126959790784535, 11.931612903225806, 8.06029058782559, 0.943448920005836, 0.5044638937222886, 0.8147508836109241, -0.001344295535841991, -2.7260183861798155, 0.0003177779627345632, -0.08420712865946785, -0.3916112960144616, -2.447256642538051, 0.5266845431545842];
const RIDGE_SD = [1.1833363403531214, 0.9417875814190464, 0.858969403602776, 0.10624816870491037, 3.3721275634695576, 0.11828556209598759, 1.5001887088204213, 0.563350380726737, 0.6200913314377864, 0.3526135712269423, 1.4454678797953961, 0.8011787192723697, 0.2884787326447887, 0.5084039724433942, 0.35074049147124814, 0.21127224958373797, 0.03551247475565174, 0.06540250637758438, 2.091065248952736, 1.5817431155028097, 0.13204065188701766, 0.07178691885342209, 0.8895419233208748, 4.0277599340967605, 1.3149902098839394, 0.2664899295917856, 0.20984676125462792, 2.027141165342722, 0.10887077995802305, 1.026432369678759, 1.1103224430267378, 0.3241913051844856, 1.0150074165222993, 1.2758273244612792, 0.68212926494389];
const RATIO_W = [-5.927692337136378, 2.5918698240740694];
const RATIO_MU = [-3.336679136519625];
const RATIO_SD = [1.5204009671390302];
const BLEND = 0.5; // weight of the regression-based probability in the logit blend

const clip = (x: number, lo: number, hi: number): number => Math.max(lo, Math.min(hi, x));
const sigmoid = (z: number): number => 1 / (1 + Math.exp(-clip(z, -30, 30)));
const logit = (p: number): number => {
  const q = clip(p, 1e-6, 1 - 1e-6);
  return Math.log(q / (1 - q));
};

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function mean(values: number[]): number {
  return values.reduce((sum, x) => sum + x, 0) / values.length;
}

function sum(values: number[]): number {
  return values.reduce((total, x) => total + x, 0);
}

// Least-squares slope of log(daily visits + 1) against day, with its t-stat:
// the slope is the daily log growth rate, the t-stat how sustained it is.
function slopeLog(act: number[]): [number, number] {
  const m = act.length;
  if (m < 2) return [0, 0];
  const ys = act.map((x) => Math.log(x + 1));
  const mx = (m - 1) / 2;
  const my = mean(ys);
  let den = 0;
  let num = 0;
  for (let i = 0; i < m; i++) {
    den += (i - mx) ** 2;
    num += (i - mx) * (ys[i] - my);
  }
  if (den === 0) return [0, 0];
  const slope = num / den;
  let t = 0;
  if (m > 2) {
    let ss = 0;
    for (let i = 0; i < m; i++) {
      const resid = ys[i] - (my + slope * (i - mx));
      ss += resid * resid;
    }
    const s2 = ss / (m - 2);
    if (s2 > 0) t = slope / Math.sqrt(s2 / den);
  }
  return [slope, t];
}

interface Game {
  id: string;
  visits: number;
  favorites: number;
  session: number;
  age: number;
  daily: number[];
}

function asNumber(value: unknown, fallback: number): number {
  const n = typeof value === 'number' ? value : Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function parseGame(raw: unknown): Game | null {
  if (raw === null || typeof raw !== 'object') return null;
  const g = raw as Record<string, unknown>;
  if (typeof g.id !== 'string' || g.id.length === 0) return null;
  const visits = asNumber(g.visits, Number.NaN);
  if (!Number.isFinite(visits)) return null;
  const rawDaily = Array.isArray(g.daily_visits) ? g.daily_visits : [];
  const daily = rawDaily.map((x) => clip(asNumber(x, 0), 0, 1e9));
  const ageRaw = asNumber(g.days_since_release, daily.length);
  return {
    id: g.id,
    visits: Math.max(0, visits),
    favorites: Math.max(0, asNumber(g.favorites, 0)),
    session: asNumber(g.avg_session_min, 12),
    age: Math.max(1, Math.floor(ageRaw)),
    daily: daily.length > 0 ? daily : [0],
  };
}

// Platform drift: the median week-over-week log change of established games
// (25,000+ visits). Viral weeks drift up, weeks where nothing broke out
// drift down; the snapshot's own games carry that signal.
function weekDrift(games: Game[]): number {
  const established: number[] = [];
  for (const g of games) {
    if (g.daily.length >= 14 && g.visits >= 25000 && g.age >= 14) {
      established.push(Math.log((sum(g.daily.slice(-7)) + 7) / (sum(g.daily.slice(-14, -7)) + 7)));
    }
  }
  if (established.length >= 5) return median(established);
  const all: number[] = [];
  for (const g of games) {
    if (g.daily.length >= 14 && g.age >= 14) {
      all.push(Math.log((sum(g.daily.slice(-7)) + 7) / (sum(g.daily.slice(-14, -7)) + 7)));
    }
  }
  return all.length > 0 ? median(all) : 0;
}

// The 35 model features, in weight order:
// proj30, proj10, proj_flat, g, slope_t, accel, lvl_log, q_fav, q_ses,
// g_x_q, gg_x_q, spike_jump, spike, spike_decline, launch_young,
// launch_band, launch_hi, launch_trend, launch_day1, age_log, drift,
// g_x_drift, q_x_drift, hist_m, v_log, med_ratio, share3, launch_min_log,
// launch_ret, proj_q, qz, launch_x_driftneg, est_grower, proj30_x_hist,
// q_x_driftneg
function gameFeatures(g: Game, drift: number): number[] {
  const d = g.daily;
  const n = d.length;
  const age = g.age;
  const V = g.visits;
  const F = g.favorites;
  const S = g.session;
  // Days before release are zeros in the 14-day window; drop them.
  const act = age > 0 && age < n ? d.slice(n - age) : [...d];
  const series = act.length > 0 ? act : [0];
  const m = series.length;
  const last3 = series.slice(-3);
  const last5 = series.slice(-5);
  const last7 = series.slice(-7);
  const L3 = mean(last3);
  const med5 = median(last5);
  const med7 = median(last7);
  const lvlRaw = 0.45 * L3 + 0.55 * med5;

  const [sAll, tAll] = slopeLog(series);
  const [s7, t7] = m >= 4 ? slopeLog(last7) : [sAll, tAll];
  let gSlope: number;
  let slopeT: number;
  if (m >= 10) {
    gSlope = 0.65 * s7 + 0.35 * sAll;
    slopeT = 0.65 * t7 + 0.35 * tAll;
  } else {
    gSlope = sAll * (m / (m + 1.5));
    slopeT = tAll;
  }
  gSlope = clip(gSlope, -0.3, 0.32);
  slopeT = clip(slopeT, -6, 10);
  let accel = 0;
  if (m >= 14) accel = slopeLog(series.slice(-7))[0] - slopeLog(series.slice(-14, -7))[0];
  else if (m >= 8) accel = slopeLog(series.slice(-4))[0] - slopeLog(series.slice(-8, -4))[0];
  accel = clip(accel, -0.4, 0.4);

  // A spike is a single-day jump of more than 4x in the last week; steady
  // growers never jump that far in one day. After a spike the level used
  // for projections reverts toward the pre-spike baseline.
  let maxJump = 0;
  let jumpIdx = -1;
  for (let t = Math.max(1, m - 7); t < m; t++) {
    const j = Math.log((series[t] + 5) / (series[t - 1] + 5));
    if (j > maxJump) {
      maxJump = j;
      jumpIdx = t;
    }
  }
  const spike = maxJump > Math.log(4) ? 1 : 0;
  let spikeDecline = 0;
  let lvlEff = lvlRaw;
  let gEff = clip(gSlope * (m / (m + 3)), -0.3, 0.28);
  if (spike === 1 && jumpIdx >= 0) {
    const peak = Math.max(...series.slice(jumpIdx));
    spikeDecline = clip(Math.log((series[m - 1] + 5) / (peak + 5)), -3, 0);
    const pre = series.slice(Math.max(0, jumpIdx - 7), jumpIdx);
    const base = pre.length > 0 ? median(pre) : med5;
    lvlEff = base + 0.1 * Math.max(0, peak - base);
    gEff = Math.min(gEff, 0);
  }
  if (m <= 2) gEff = 0;

  const need = Math.max(100000 - V, 1);
  const future = (horizon: number): number => {
    let total = 0;
    for (let t = 1; t <= 30; t++) total += lvlEff * Math.exp(gEff * Math.min(t, horizon));
    return total;
  };
  const proj30 = clip(Math.log(Math.max(future(30), 1) / need), -3.5, 2.5);
  const proj10 = clip(Math.log(Math.max(future(10), 1) / need), -3.5, 2.5);
  const projFlat = clip(Math.log(Math.max(30 * lvlEff, 1) / need), -3.5, 2.5);
  const growGain = proj30 - proj10;

  // Staying power: favorites share (shrunk toward a prior) and session length.
  const qFav = clip(Math.log((F + 3) / (V + 60)), -6, -0.5);
  const qSes = clip(Math.log(Math.max(S, 0.5) / 12), -2.5, 2);
  const quality = qFav + 1.2 * qSes;

  // New launches: mid-level launches with staying power can break out;
  // launches above ~1,500 visits a day are usually launch spikes that fade.
  const launchYoung = age <= 5 ? 1 : 0;
  const lvlLogRaw = Math.log(lvlRaw + 1);
  const launchBand = launchYoung * Math.exp(-((lvlLogRaw - Math.log(1000)) ** 2) / (2 * 0.75 ** 2));
  const launchHi = launchYoung * Math.max(0, lvlLogRaw - Math.log(1500));
  const launchTrend =
    m >= 2 ? launchYoung * clip(Math.log((series[m - 1] + 5) / (series[0] + 5)) / (m - 1), -0.8, 0.8) : 0;
  const launchDay1 = launchYoung * Math.log(series[0] + 1);
  const launchMinLog = launchYoung * Math.log(Math.min(...series) + 1);
  const launchRet = m >= 2 ? launchYoung * clip(Math.log((series[1] + 5) / (series[0] + 5)), -1.5, 1.5) : 0;

  // Quality-adjusted persistence: better games keep growing for longer, and
  // the whole platform's drift stretches or shortens that horizon.
  const qzRaw = 0.7 * ((qFav + 3.0986) / 0.5634) + 0.5 * ((qSes + 0.025) / 0.6201);
  let horizonQ = clip(11 + 9 * qzRaw, 4, 30) * clip(1 + drift * 1.2, 0.55, 1.45);
  horizonQ = clip(horizonQ, 3, 30);
  let futureQ = 0;
  for (let t = 1; t <= 30; t++) futureQ += lvlEff * Math.exp(gEff * Math.min(t, horizonQ));
  const projQ = clip(Math.log(Math.max(futureQ, 1) / need), -3.5, 2.5);

  const driftNeg = Math.min(drift, 0);
  return [
    proj30,
    proj10,
    projFlat,
    gSlope,
    slopeT,
    accel,
    Math.log(lvlEff + 1),
    qFav,
    qSes,
    gSlope * quality,
    growGain * quality,
    clip(maxJump, 0, 4.5),
    spike,
    spikeDecline,
    launchYoung,
    launchBand,
    launchHi,
    launchTrend,
    launchDay1,
    Math.log(age),
    drift,
    gSlope * drift * 5,
    quality * drift * 2,
    Math.min(m, 14),
    Math.log(V + 1),
    clip(med7 / (L3 + 1), 0, 2),
    clip(sum(last3) / (sum(last7) + 1), 0, 1),
    launchMinLog,
    launchRet,
    projQ,
    clip(qzRaw, -3, 3),
    launchYoung * driftNeg * 10,
    age >= 14 && slopeT > 1.5 ? proj30 : 0,
    proj30 * (m >= 8 ? 1 : 0.45),
    quality * driftNeg * 3,
  ];
}

function linearScore(weights: number[], mu: number[], sd: number[], feats: number[]): number {
  let z = weights[0];
  for (let i = 0; i < feats.length; i++) z += weights[i + 1] * ((feats[i] - mu[i]) / sd[i]);
  return z;
}

function breakoutProbability(feats: number[], need: number): number {
  const pLog = sigmoid(linearScore(LOG_W, LOG_MU, LOG_SD, feats));
  const logFuture = linearScore(RIDGE_W, RIDGE_MU, RIDGE_SD, feats);
  const ratio = logFuture - Math.log(Math.max(need, 1));
  const pReg = sigmoid(RATIO_W[0] + RATIO_W[1] * ((ratio - RATIO_MU[0]) / RATIO_SD[0]));
  return sigmoid((1 - BLEND) * logit(pLog) + BLEND * logit(pReg));
}

const DISCOUNT = Array.from({ length: 10 }, (_, i) => 1 / Math.log2(i + 2));

// Grow the list while the next pick is expected to raise the score: a pick
// below the expected breakout count is nearly free (the score's denominator
// is already set by the breakouts), beyond it a pick must beat the running
// expected score. A strongly negative drift with only weak candidates is a
// week where nothing broke out, answered with the empty list.
function choosePicks(scored: Array<[string, number]>, drift: number): string[] {
  if (scored.length === 0) return [];
  const p1 = scored[0][1];
  const top3 = sum(scored.slice(0, 3).map(([, p]) => p));
  if ((drift <= -0.115 && p1 <= 0.5 && top3 <= 1.2) || (drift <= -0.135 && p1 <= 0.65)) return [];
  let tHat: number;
  // In a viral week more than 10 games break out, so the score's denominator
  // is already maxed and a bottom pick with even a small probability can only
  // add gain; the probability floor is therefore lower there than elsewhere.
  let pFloor = 0.04;
  if (drift >= 0.08) {
    tHat = 10;
    pFloor = 0.015;
  } else if (drift <= -0.02) tHat = sum(scored.slice(0, 12).map(([, p]) => p));
  else tHat = sum(scored.slice(0, 15).map(([, p]) => p));
  const tRound = Math.round(clip(tHat, 0, 10));
  const picks: string[] = [];
  let gain = 0;
  for (let k = 1; k <= Math.min(10, scored.length); k++) {
    const [id, p] = scored[k - 1];
    if (p < pFloor && k > 1) break;
    if (k === 1) {
      picks.push(id);
      gain += p * DISCOUNT[0];
      continue;
    }
    const denomN = Math.max(k - 1, tRound, 1);
    const denom = sum(DISCOUNT.slice(0, Math.min(denomN, 10)));
    const runScore = denom > 0 ? gain / denom : 0;
    if (k - 1 < tHat || p > 0.85 * runScore) {
      picks.push(id);
      gain += p * DISCOUNT[k - 1];
    } else {
      break;
    }
  }
  return picks;
}

function solveSnapshot(text: string): string[] {
  const clean = text.charCodeAt(0) === 0xfeff ? text.slice(1) : text;
  const snapshot = JSON.parse(clean) as { games?: unknown };
  const rawGames = Array.isArray(snapshot.games) ? snapshot.games : [];
  const games: Game[] = [];
  const seen = new Set<string>();
  for (const raw of rawGames) {
    const g = parseGame(raw);
    if (g !== null && !seen.has(g.id)) {
      seen.add(g.id);
      games.push(g);
    }
  }
  const drift = weekDrift(games);
  const scored: Array<[string, number]> = [];
  for (const g of games) {
    if (g.visits >= 25000) continue;
    const feats = gameFeatures(g, drift);
    const p = breakoutProbability(feats, Math.max(100000 - g.visits, 1));
    scored.push([g.id, Number.isFinite(p) ? p : 0]);
  }
  scored.sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
  return choosePicks(scored, drift);
}

function solveFile(inputPath: string, outputPath: string): void {
  let ranked: string[] = [];
  try {
    ranked = solveSnapshot(readFileSync(inputPath, 'utf8'));
  } catch {
    ranked = [];
  }
  writeFileSync(outputPath, `${JSON.stringify({ ranked })}\n`);
}

const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
mkdirSync(outputDir, { recursive: true });
let entries: string[] = [];
try {
  entries = readdirSync(inputDir).sort();
} catch {
  entries = [];
}
for (const name of entries) {
  if (!name.endsWith('.in')) continue;
  const inputPath = join(inputDir, name);
  try {
    if (!statSync(inputPath).isFile()) continue;
  } catch {
    continue;
  }
  solveFile(inputPath, join(outputDir, `${name.slice(0, -3)}.out`));
}
