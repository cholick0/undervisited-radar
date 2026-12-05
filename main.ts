// Undervisited Radar — recorded rebuild.
//
// Task: given one snapshot of game records, name up to ten games that sit
// below 25,000 total visits yet look likely to reach 100,000 visits within
// the next thirty days, most likely first. An empty answer is correct for a
// week in which nothing breaks out, so the program must also know when to
// stay silent.
//
// Method, in three layers:
//
//   1. Per-game evidence. From the fourteen daily counts we derive a robust
//      current level, a shrunk log-growth slope with its t-statistic and
//      acceleration, and a spike detector: a single-day jump beyond 4x in
//      the last week marks a fading spike, so the projected level falls
//      back toward the pre-spike baseline and growth is capped at zero.
//      Games five days old or younger get launch features (a Gaussian band
//      around 1,000 visits a day, a hinge above 1,500, day-one level,
//      retention, floor), because mid-sized launches with staying power
//      break out while huge launch spikes usually fade. Staying power is
//      read from the favorites share and the average session length.
//   2. Mechanistic projections. The robust level is extrapolated under the
//      effective growth rate for 10 and 30 days, flat, and under a
//      persistence horizon that stretches with quality and platform drift.
//      Each projection becomes the log ratio of expected visits to the
//      visits still needed for 100,000.
//   3. Two fitted scorers over 35 standardized features: a logistic model
//      of breakout probability and a ridge model of log visits over the
//      next thirty days, the latter mapped through its own logistic on
//      log(predicted / needed). The pair is averaged on the logit scale.
//      Weights were fitted on the kit's twelve practice snapshots
//      (2,325 eligible games, 68 breakouts) and are embedded below.
//
// List policy: games are ordered by blended probability, ties broken by id
// so two runs agree byte for byte. The list grows greedily while the next
// candidate is expected to raise the discounted score; the expected number
// of breakouts comes from the top probabilities within a drift band. The
// platform drift — the median week-over-week log change of established
// games — separates viral weeks (drift at or above 0.08: fill all ten
// slots, probability floor 0.015) from quiet ones (floor 0.04), and a
// strongly negative drift with only weak candidates returns the empty
// list a nothing-broke-out week requires.
//
// Contract: reads /input/<id>.in, writes /output/<id>.out containing
// {"ranked":[...]}. MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override the
// mounts for local runs. Node 22 standard library only, no network, no
// randomness; malformed input yields an empty list instead of a crash.

import { mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// Fitted model. Feature order (35):
//   proj30, proj10, proj_flat, g, slope_t, accel, lvl_log, q_fav, q_ses,
//   g_x_q, gg_x_q, spike_jump, spike, spike_decline, launch_young,
//   launch_band, launch_hi, launch_trend, launch_day1, age_log, drift,
//   g_x_drift, q_x_drift, hist_m, v_log, med_ratio, share3,
//   launch_min_log, launch_ret, proj_q, qz, launch_x_driftneg,
//   est_grower, proj30_x_hist, q_x_driftneg
// Each weight vector starts with its intercept; mu/sd standardize features.
// ---------------------------------------------------------------------------
const MODEL = {
  logisticW: [-5.748929148199287, 0.1638499513422459, 0.3269617073079165, 0.12297878576715802, 0.12522425130173942, 0.23902396238406237, -0.5545193898568566, 0.26808480178047495, 0.2580646763164257, 0.27506684109369306, -0.1404744294423369, 0.22941746817827466, -0.1324325782920303, -0.23447291857363498, 0.19150399345373806, 0.08076492891154202, 0.11069013155057415, -0.44135277041989346, -0.023248855651862205, 0.034103151155724466, -0.15799024026513592, 0.5914176927955258, -0.04086921369346665, 0.0763109599854054, 0.21793016282135502, 0.030750949320205598, -0.19607549920278133, 0.13550869331540089, 0.0701957220640144, 0.06038408545707888, 0.26538120031163986, 0.2758934622962794, 0.41659584570688374, 0.8683931154452662, 0.12165768405887009, -0.21876457098700228],
  logisticMu: [-2.6451606691189244, -2.7657103092348634, -2.7969340285708695, 0.013916614602193124, 0.06447246580153465, 0.012801177513932324, 4.690817315552601, -3.0986001298944315, -0.025014173001005443, -0.038297278617530836, -0.37085391191092243, 0.5388522572207446, 0.09161290322580645, -0.13191261962030087, 0.14365591397849461, 0.06276011209681143, 0.0030731542346384188, -0.00013195293689371166, 0.8405015657031601, 3.5727746340272803, -0.0033013586411923387, 0.016907167457106843, 0.016126959790784535, 11.931612903225806, 8.06029058782559, 0.943448920005836, 0.5044638937222886, 0.8147508836109241, -0.001344295535841991, -2.7260183861798155, 0.0003177779627345632, -0.08420712865946785, -0.3916112960144616, -2.447256642538051, 0.5266845431545842],
  logisticSd: [1.1833363403531214, 0.9417875814190464, 0.858969403602776, 0.10624816870491037, 3.3721275634695576, 0.11828556209598759, 1.5001887088204213, 0.563350380726737, 0.6200913314377864, 0.3526135712269423, 1.4454678797953961, 0.8011787192723697, 0.2884787326447887, 0.5084039724433942, 0.35074049147124814, 0.21127224958373797, 0.03551247475565174, 0.06540250637758438, 2.091065248952736, 1.5817431155028097, 0.13204065188701766, 0.07178691885342209, 0.8895419233208748, 4.0277599340967605, 1.3149902098839394, 0.2664899295917856, 0.20984676125462792, 2.027141165342722, 0.10887077995802305, 1.026432369678759, 1.1103224430267378, 0.3241913051844856, 1.0150074165222993, 1.2758273244612792, 0.68212926494389],
  ridgeW: [8.110303020556342, 0.1455151352713548, -0.08513651553670915, -0.206969199530838, 0.049410269658552906, 0.3233480362078943, -0.1883194784654567, 1.3812721132454633, 0.008239574895087125, 0.06764730968203332, -0.009243591551488706, 0.05106520846785197, -0.06404809734251131, -0.019979995457528592, 0.13011059436162925, 0.27868349526582603, 0.011622476164647873, -0.04556981421298234, 0.05346666815469788, -0.15169998281887812, -0.056489363504575146, 0.16214901786263955, 0.033767809110223757, 0.08742581693775356, 0.13768620636579637, -0.020853259218985728, -0.028498301894931043, 0.0534884812886146, -0.04854211972807231, -0.015664611224854578, 0.26649247177814034, 0.03363102630339281, 0.0645030199426091, 0.06279024500120414, -0.037813233614269665, -0.011567668532072624],
  ridgeMu: [-2.6451606691189244, -2.7657103092348634, -2.7969340285708695, 0.013916614602193124, 0.06447246580153465, 0.012801177513932324, 4.690817315552601, -3.0986001298944315, -0.025014173001005443, -0.038297278617530836, -0.37085391191092243, 0.5388522572207446, 0.09161290322580645, -0.13191261962030087, 0.14365591397849461, 0.06276011209681143, 0.0030731542346384188, -0.00013195293689371166, 0.8405015657031601, 3.5727746340272803, -0.0033013586411923387, 0.016907167457106843, 0.016126959790784535, 11.931612903225806, 8.06029058782559, 0.943448920005836, 0.5044638937222886, 0.8147508836109241, -0.001344295535841991, -2.7260183861798155, 0.0003177779627345632, -0.08420712865946785, -0.3916112960144616, -2.447256642538051, 0.5266845431545842],
  ridgeSd: [1.1833363403531214, 0.9417875814190464, 0.858969403602776, 0.10624816870491037, 3.3721275634695576, 0.11828556209598759, 1.5001887088204213, 0.563350380726737, 0.6200913314377864, 0.3526135712269423, 1.4454678797953961, 0.8011787192723697, 0.2884787326447887, 0.5084039724433942, 0.35074049147124814, 0.21127224958373797, 0.03551247475565174, 0.06540250637758438, 2.091065248952736, 1.5817431155028097, 0.13204065188701766, 0.07178691885342209, 0.8895419233208748, 4.0277599340967605, 1.3149902098839394, 0.2664899295917856, 0.20984676125462792, 2.027141165342722, 0.10887077995802305, 1.026432369678759, 1.1103224430267378, 0.3241913051844856, 1.0150074165222993, 1.2758273244612792, 0.68212926494389],
  ratioW: [-5.927692337136378, 2.5918698240740694],
  ratioMu: -3.336679136519625,
  ratioSd: 1.5204009671390302,
  ridgeShare: 0.5,
};

const ELIGIBILITY_CEILING = 25000;
const BREAKOUT_TARGET = 100000;
const MAX_PICKS = 10;

// ---------------------------------------------------------------------------
// Small numeric helpers.
// ---------------------------------------------------------------------------
function clamp(x: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, x));
}

function sigmoid(z: number): number {
  return 1 / (1 + Math.exp(-clamp(z, -30, 30)));
}

function logitOf(p: number): number {
  const q = clamp(p, 1e-6, 1 - 1e-6);
  return Math.log(q / (1 - q));
}

function medianOf(values: number[]): number {
  if (values.length === 0) return 0;
  const ordered = [...values].sort((a, b) => a - b);
  const middle = Math.floor(ordered.length / 2);
  return ordered.length % 2 === 1 ? ordered[middle] : (ordered[middle - 1] + ordered[middle]) / 2;
}

function averageOf(values: number[]): number {
  let total = 0;
  for (const v of values) total += v;
  return total / values.length;
}

function totalOf(values: number[]): number {
  let total = 0;
  for (const v of values) total += v;
  return total;
}

// Ordinary least squares of log(daily + 1) on day index. Returns the slope
// (daily log growth) and its t-statistic (how sustained that growth is).
function fitLogSlope(days: number[]): { slope: number; tStat: number } {
  const m = days.length;
  if (m < 2) return { slope: 0, tStat: 0 };
  const ys = days.map((x) => Math.log(x + 1));
  const meanX = (m - 1) / 2;
  const meanY = averageOf(ys);
  let sxx = 0;
  let sxy = 0;
  for (let i = 0; i < m; i++) {
    sxx += (i - meanX) ** 2;
    sxy += (i - meanX) * (ys[i] - meanY);
  }
  if (sxx === 0) return { slope: 0, tStat: 0 };
  const slope = sxy / sxx;
  let tStat = 0;
  if (m > 2) {
    let residualSum = 0;
    for (let i = 0; i < m; i++) {
      const residual = ys[i] - (meanY + slope * (i - meanX));
      residualSum += residual * residual;
    }
    const variance = residualSum / (m - 2);
    if (variance > 0) tStat = slope / Math.sqrt(variance / sxx);
  }
  return { slope, tStat };
}

// ---------------------------------------------------------------------------
// Snapshot parsing. Anything unusable is defaulted or skipped; the caller
// turns a hard parse failure into an empty answer.
// ---------------------------------------------------------------------------
interface SnapshotGame {
  id: string;
  visits: number;
  favorites: number;
  sessionMin: number;
  ageDays: number;
  daily: number[];
}

function readNumber(value: unknown, fallback: number): number {
  const n = typeof value === 'number' ? value : Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function toGame(raw: unknown): SnapshotGame | null {
  if (raw === null || typeof raw !== 'object') return null;
  const record = raw as Record<string, unknown>;
  if (typeof record.id !== 'string' || record.id.length === 0) return null;
  const visits = readNumber(record.visits, Number.NaN);
  if (!Number.isFinite(visits)) return null;
  const dailyRaw = Array.isArray(record.daily_visits) ? record.daily_visits : [];
  const daily = dailyRaw.map((x) => clamp(readNumber(x, 0), 0, 1e9));
  const ageRaw = readNumber(record.days_since_release, daily.length);
  return {
    id: record.id,
    visits: Math.max(0, visits),
    favorites: Math.max(0, readNumber(record.favorites, 0)),
    sessionMin: readNumber(record.avg_session_min, 12),
    ageDays: Math.max(1, Math.floor(ageRaw)),
    daily: daily.length > 0 ? daily : [0],
  };
}

// Platform drift: median week-over-week log change among established games
// (25,000+ visits, at least fourteen days old). Viral weeks drift up;
// weeks where nothing broke out drift down. Falls back to every game with
// a full window when too few established games qualify.
function platformDrift(games: SnapshotGame[]): number {
  const weeklyChange = (g: SnapshotGame): number =>
    Math.log((totalOf(g.daily.slice(-7)) + 7) / (totalOf(g.daily.slice(-14, -7)) + 7));
  const established: number[] = [];
  for (const g of games) {
    if (g.daily.length >= 14 && g.visits >= ELIGIBILITY_CEILING && g.ageDays >= 14) {
      established.push(weeklyChange(g));
    }
  }
  if (established.length >= 5) return medianOf(established);
  const everyone: number[] = [];
  for (const g of games) {
    if (g.daily.length >= 14 && g.ageDays >= 14) everyone.push(weeklyChange(g));
  }
  return everyone.length > 0 ? medianOf(everyone) : 0;
}

// ---------------------------------------------------------------------------
// Feature construction.
// ---------------------------------------------------------------------------
function projectTotal(level: number, growth: number, horizonDays: number): number {
  let total = 0;
  for (let t = 1; t <= 30; t++) total += level * Math.exp(growth * Math.min(t, horizonDays));
  return total;
}

function buildFeatures(game: SnapshotGame, drift: number): number[] {
  const window = game.daily;
  const windowLen = window.length;
  const age = game.ageDays;
  // Days before release are zeros at the head of the window; drop them so
  // slopes and levels describe only the days the game existed.
  const active = age > 0 && age < windowLen ? window.slice(windowLen - age) : [...window];
  const series = active.length > 0 ? active : [0];
  const m = series.length;
  const last3 = series.slice(-3);
  const last5 = series.slice(-5);
  const last7 = series.slice(-7);
  const mean3 = averageOf(last3);
  const median5 = medianOf(last5);
  const median7 = medianOf(last7);
  const rawLevel = 0.45 * mean3 + 0.55 * median5;

  // Growth: blend the last week with the whole window when history allows,
  // otherwise shrink the whole-window slope toward zero for short series.
  const whole = fitLogSlope(series);
  const recent = m >= 4 ? fitLogSlope(last7) : whole;
  let growth: number;
  let slopeT: number;
  if (m >= 10) {
    growth = 0.65 * recent.slope + 0.35 * whole.slope;
    slopeT = 0.65 * recent.tStat + 0.35 * whole.tStat;
  } else {
    growth = whole.slope * (m / (m + 1.5));
    slopeT = whole.tStat;
  }
  growth = clamp(growth, -0.3, 0.32);
  slopeT = clamp(slopeT, -6, 10);
  let accel = 0;
  if (m >= 14) accel = fitLogSlope(series.slice(-7)).slope - fitLogSlope(series.slice(-14, -7)).slope;
  else if (m >= 8) accel = fitLogSlope(series.slice(-4)).slope - fitLogSlope(series.slice(-8, -4)).slope;
  accel = clamp(accel, -0.4, 0.4);

  // Spike scan: the largest single-day log jump inside the last week.
  // Beyond 4x the game is treated as a fading spike — its projection level
  // reverts to the pre-spike baseline plus a tenth of the excess, and its
  // effective growth is capped at zero.
  let biggestJump = 0;
  let jumpAt = -1;
  for (let t = Math.max(1, m - 7); t < m; t++) {
    const jump = Math.log((series[t] + 5) / (series[t - 1] + 5));
    if (jump > biggestJump) {
      biggestJump = jump;
      jumpAt = t;
    }
  }
  const isSpike = biggestJump > Math.log(4) ? 1 : 0;
  let spikeDecline = 0;
  let level = rawLevel;
  let effectiveGrowth = clamp(growth * (m / (m + 3)), -0.3, 0.28);
  if (isSpike === 1 && jumpAt >= 0) {
    const peak = Math.max(...series.slice(jumpAt));
    spikeDecline = clamp(Math.log((series[m - 1] + 5) / (peak + 5)), -3, 0);
    const before = series.slice(Math.max(0, jumpAt - 7), jumpAt);
    const baseline = before.length > 0 ? medianOf(before) : median5;
    level = baseline + 0.1 * Math.max(0, peak - baseline);
    effectiveGrowth = Math.min(effectiveGrowth, 0);
  }
  if (m <= 2) effectiveGrowth = 0;

  // Projections against the visits still needed.
  const needed = Math.max(BREAKOUT_TARGET - game.visits, 1);
  const logRatio = (projected: number): number => clamp(Math.log(Math.max(projected, 1) / needed), -3.5, 2.5);
  const proj30 = logRatio(projectTotal(level, effectiveGrowth, 30));
  const proj10 = logRatio(projectTotal(level, effectiveGrowth, 10));
  const projFlat = logRatio(30 * level);
  const growthGain = proj30 - proj10;

  // Staying power from favorites share (shrunk) and session length.
  const favShare = clamp(Math.log((game.favorites + 3) / (game.visits + 60)), -6, -0.5);
  const sessionLog = clamp(Math.log(Math.max(game.sessionMin, 0.5) / 12), -2.5, 2);
  const quality = favShare + 1.2 * sessionLog;

  // Launch features, active only for games at most five days old.
  const young = age <= 5 ? 1 : 0;
  const levelLog = Math.log(rawLevel + 1);
  const launchBand = young * Math.exp(-((levelLog - Math.log(1000)) ** 2) / (2 * 0.75 ** 2));
  const launchHi = young * Math.max(0, levelLog - Math.log(1500));
  const launchTrend =
    m >= 2 ? young * clamp(Math.log((series[m - 1] + 5) / (series[0] + 5)) / (m - 1), -0.8, 0.8) : 0;
  const launchDay1 = young * Math.log(series[0] + 1);
  const launchFloor = young * Math.log(Math.min(...series) + 1);
  const launchRetention = m >= 2 ? young * clamp(Math.log((series[1] + 5) / (series[0] + 5)), -1.5, 1.5) : 0;

  // Quality- and drift-adjusted persistence horizon for the fourth
  // projection: better games in a rising platform keep growing longer.
  const qualityZ = 0.7 * ((favShare + 3.0986) / 0.5634) + 0.5 * ((sessionLog + 0.025) / 0.6201);
  let horizon = clamp(11 + 9 * qualityZ, 4, 30) * clamp(1 + drift * 1.2, 0.55, 1.45);
  horizon = clamp(horizon, 3, 30);
  const projQ = logRatio(projectTotal(level, effectiveGrowth, horizon));

  const driftNeg = Math.min(drift, 0);
  return [
    proj30,
    proj10,
    projFlat,
    growth,
    slopeT,
    accel,
    Math.log(level + 1),
    favShare,
    sessionLog,
    growth * quality,
    growthGain * quality,
    clamp(biggestJump, 0, 4.5),
    isSpike,
    spikeDecline,
    young,
    launchBand,
    launchHi,
    launchTrend,
    launchDay1,
    Math.log(age),
    drift,
    growth * drift * 5,
    quality * drift * 2,
    Math.min(m, 14),
    Math.log(game.visits + 1),
    clamp(median7 / (mean3 + 1), 0, 2),
    clamp(totalOf(last3) / (totalOf(last7) + 1), 0, 1),
    launchFloor,
    launchRetention,
    projQ,
    clamp(qualityZ, -3, 3),
    young * driftNeg * 10,
    age >= 14 && slopeT > 1.5 ? proj30 : 0,
    proj30 * (m >= 8 ? 1 : 0.45),
    quality * driftNeg * 3,
  ];
}

// ---------------------------------------------------------------------------
// Scoring: standardized linear predictors, blended on the logit scale.
// ---------------------------------------------------------------------------
function linearPredict(weights: number[], mu: number[], sd: number[], features: number[]): number {
  let z = weights[0];
  for (let i = 0; i < features.length; i++) {
    // A non-finite feature (an overflow in a projection, say) falls back to
    // its training mean instead of poisoning the whole score with NaN.
    const value = Number.isFinite(features[i]) ? features[i] : mu[i];
    z += weights[i + 1] * ((value - mu[i]) / sd[i]);
  }
  return z;
}

function breakoutChance(features: number[], needed: number): number {
  const direct = sigmoid(linearPredict(MODEL.logisticW, MODEL.logisticMu, MODEL.logisticSd, features));
  const logFuture = linearPredict(MODEL.ridgeW, MODEL.ridgeMu, MODEL.ridgeSd, features);
  const ratio = logFuture - Math.log(Math.max(needed, 1));
  const viaRegression = sigmoid(MODEL.ratioW[0] + MODEL.ratioW[1] * ((ratio - MODEL.ratioMu) / MODEL.ratioSd));
  const blended = (1 - MODEL.ridgeShare) * logitOf(direct) + MODEL.ridgeShare * logitOf(viaRegression);
  return sigmoid(blended);
}

// ---------------------------------------------------------------------------
// List policy. DISCOUNTS[i] is the score weight of rank i+1.
// ---------------------------------------------------------------------------
const DISCOUNTS = Array.from({ length: MAX_PICKS }, (_, i) => 1 / Math.log2(i + 2));

function selectRanked(scored: Array<[string, number]>, drift: number): string[] {
  if (scored.length === 0) return [];
  const best = scored[0][1];
  const top3Mass = totalOf(scored.slice(0, 3).map(([, p]) => p));
  // Nothing-broke-out gate: a falling platform with only weak candidates.
  if ((drift <= -0.115 && best <= 0.5 && top3Mass <= 1.2) || (drift <= -0.135 && best <= 0.65)) {
    return [];
  }
  // Expected breakout count and probability floor by drift band. In a
  // viral week more than ten games break out, so the score denominator is
  // already at its maximum and even a faint bottom pick can only add gain.
  let expectedBreakouts: number;
  let probabilityFloor = 0.04;
  if (drift >= 0.08) {
    expectedBreakouts = 10;
    probabilityFloor = 0.015;
  } else if (drift <= -0.02) {
    expectedBreakouts = totalOf(scored.slice(0, 12).map(([, p]) => p));
  } else {
    expectedBreakouts = totalOf(scored.slice(0, 15).map(([, p]) => p));
  }
  const expectedRounded = Math.round(clamp(expectedBreakouts, 0, MAX_PICKS));
  const picks: string[] = [];
  let expectedGain = 0;
  const limit = Math.min(MAX_PICKS, scored.length);
  for (let rank = 1; rank <= limit; rank++) {
    const [id, p] = scored[rank - 1];
    if (rank > 1 && p < probabilityFloor) break;
    if (rank === 1) {
      picks.push(id);
      expectedGain += p * DISCOUNTS[0];
      continue;
    }
    // A pick inside the expected breakout count is nearly free because the
    // denominator is already set by the breakouts; beyond it, the pick
    // must beat 85% of the running expected score to earn its place.
    const denominatorTerms = Math.max(rank - 1, expectedRounded, 1);
    const denominator = totalOf(DISCOUNTS.slice(0, Math.min(denominatorTerms, MAX_PICKS)));
    const runningScore = denominator > 0 ? expectedGain / denominator : 0;
    if (rank - 1 < expectedBreakouts || p > 0.85 * runningScore) {
      picks.push(id);
      expectedGain += p * DISCOUNTS[rank - 1];
    } else {
      break;
    }
  }
  return picks;
}

// ---------------------------------------------------------------------------
// Snapshot driver and file I/O.
// ---------------------------------------------------------------------------
function rankSnapshot(text: string): string[] {
  const clean = text.charCodeAt(0) === 0xfeff ? text.slice(1) : text;
  const snapshot = JSON.parse(clean) as { games?: unknown };
  const rawGames = Array.isArray(snapshot.games) ? snapshot.games : [];
  const games: SnapshotGame[] = [];
  const seenIds = new Set<string>();
  for (const raw of rawGames) {
    const game = toGame(raw);
    if (game !== null && !seenIds.has(game.id)) {
      seenIds.add(game.id);
      games.push(game);
    }
  }
  const drift = platformDrift(games);
  const scored: Array<[string, number]> = [];
  for (const game of games) {
    if (game.visits >= ELIGIBILITY_CEILING) continue;
    const features = buildFeatures(game, drift);
    const chance = breakoutChance(features, Math.max(BREAKOUT_TARGET - game.visits, 1));
    scored.push([game.id, Number.isFinite(chance) ? chance : 0]);
  }
  scored.sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
  return selectRanked(scored, drift);
}

function processFile(inputPath: string, outputPath: string): void {
  let ranked: string[] = [];
  try {
    ranked = rankSnapshot(readFileSync(inputPath, 'utf8'));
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
  processFile(inputPath, join(outputDir, `${name.slice(0, -3)}.out`));
}
