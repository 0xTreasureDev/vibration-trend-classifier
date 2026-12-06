"""Vibration trend classification and onset estimation.

Reads one irregularly sampled vibration series per .in file (JSON with
"timestamps" and "values") from MAKEFUN_INPUT_DIR and writes one JSON line
{"label": ..., "onset_time": ...} per case to MAKEFUN_OUTPUT_DIR.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  Pure Python standard library, deterministic.
"""

import json
import math
import os
import sys
from bisect import bisect_left, bisect_right

LOG = math.log


def med(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def percentile(sorted_xs, q):
    n = len(sorted_xs)
    if n == 0:
        return 0.0
    i = int(q * n)
    if i >= n:
        i = n - 1
    return sorted_xs[i]


def floor_cut(values):
    """Top value of a separated low 'inactive floor' cluster, or None.

    The floor readings sit in a tight cluster far below the operating
    levels, split from them by the largest multiplicative gap in the
    lower half of the sorted values.  A genuine low operating level (the
    early plateau of a step) is protected by requiring the cluster top
    to be far below the median of the top half of the values.
    """
    s = sorted(values)
    n = len(s)
    if n < 8:
        return None
    mid = med(s)
    top_half_med = med(s[n // 2:])
    best_j = -1
    best_r = 1.0
    for j in range(n - 1):
        if s[j] <= mid and s[j] > 0.0:
            r = s[j + 1] / s[j]
            if r > best_r:
                best_r = r
                best_j = j
    if best_j >= 0 and best_r >= 1.9 and s[best_j] <= 0.2 * top_half_med:
        return s[best_j]
    return None


def rolling_median(xs, w):
    """Centered rolling median with window w (odd), shrinking at edges."""
    n = len(xs)
    if n == 0:
        return []
    if w > n:
        w = n if n % 2 == 1 else n - 1
    if w < 1:
        w = 1
    half = w // 2
    out = []
    for i in range(n):
        seg = xs[max(0, i - half):min(n, i + half + 1)]
        out.append(med(seg))
    return out


def classify(times, values):
    n = len(times)
    if n == 0:
        return "insufficient_data", None

    cut = floor_cut(values)
    active = [(t, v) for (t, v) in zip(times, values)
              if cut is None or v > cut]

    # Rule A: fewer than 15 active readings.
    if len(active) < 15:
        return "insufficient_data", None
    # Rule B: active readings span less than 14 days.
    if active[-1][0] - active[0][0] < 14.0:
        return "insufficient_data", None

    at = [t for (t, _) in active]
    av = [v for (_, v) in active]
    m = len(active)

    # A recurring low mode: a tight cluster at the series minimum,
    # spread over the whole timeline (a duty-cycle floor that the
    # global gap test cannot separate), as opposed to a genuine low
    # operating level, which sits in one contiguous stretch.
    lowmode = set()
    vmin = min(av)
    if vmin > 0:
        cluster_idx = [i for i in range(m) if av[i] <= vmin * 2.5]
        if 5 <= len(cluster_idx) < m:
            top = max(av[i] for i in cluster_idx)
            rest = [v for v in av if v > top]
            third = max(1, m // 3)
            if (rest and top <= 0.45 * med(rest) and top <= 2.0 * vmin
                    and any(i < third for i in cluster_idx)
                    and any(i >= m - third for i in cluster_idx)):
                lowmode = set(cluster_idx)

    # Clean series for level analysis: drop low-mode readings and
    # local dips far below the neighbourhood level (sensor glitches
    # inside active periods).  Counts and spans above keep them, as
    # the brief requires.
    clean = []
    for i in range(m):
        if i in lowmode:
            continue
        lo = max(0, i - 5)
        hi = min(m, i + 6)
        neigh = med([av[j] for j in range(lo, hi) if j != i] or [av[i]])
        if av[i] >= 0.5 * neigh:
            clean.append(active[i])
    if len(clean) < max(10, m // 2):
        clean = active

    ct = [t for (t, _) in clean]
    cy = [LOG(v) for (_, v) in clean]
    k = len(clean)
    curve = rolling_median(cy, 7)

    sorted_curve = sorted(curve)
    base = min(percentile(sorted_curve, 0.30), med(curve[:max(5, k // 4)]))

    label, onset = analyse(ct, cy, curve, base, at)
    return label, onset


def find_excursions(curve, base, removed):
    """Runs of the smoothed log-level curve above base*1.16, bridging
    gaps of at most two indices, skipping indices marked removed."""
    eth = base + LOG(1.16)
    runs = []
    for i in range(len(curve)):
        if curve[i] > eth and not removed[i]:
            if runs and i - runs[-1][1] <= 3:
                runs[-1][1] = i
                runs[-1][2] += 1
            else:
                runs.append([i, i, 1])
    return [(s, e) for (s, e, cnt) in runs if cnt >= 4 and e - s + 1 >= 4]


def refine_onset(ct, cy, start, pre_level):
    """First raw reading near start whose departure from pre_level is
    sustained: the reading itself is clearly above the pre level and
    the median of the following readings stays clearly above it, so a
    brief regime flicker does not count as the onset."""
    thr = pre_level + LOG(1.10)
    med_thr = pre_level + LOG(1.12)
    lo = max(0, start - 10)
    hi = min(len(cy) - 1, start + 24)
    for j in range(lo, hi + 1):
        if cy[j] > thr:
            nxt = cy[j:j + 5]
            if len(nxt) < 2 or med(nxt) > med_thr:
                # A noise cluster regresses within a few readings;
                # a genuine departure is still elevated ten
                # readings on.
                nxt10 = cy[j:j + 10]
                if len(nxt10) < 4 or med(nxt10) > pre_level + LOG(1.08):
                    return j
    return start


def onset_time(ct, j):
    if j <= 0:
        return ct[0]
    return 0.5 * (ct[j - 1] + ct[j])


def analyse(ct, cy, curve, base, at):
    k = len(ct)
    removed = [False] * k
    for _attempt in range(12):
        runs = find_excursions(curve, base, removed)
        # Merge runs separated by at most 5 days: a noisy threshold
        # crossing zone is one excursion, not many fragments.
        merged = []
        for (s, e) in runs:
            if merged and ct[s] - ct[merged[-1][1]] <= 5.0:
                merged[-1] = (merged[-1][0], e)
            else:
                merged.append((s, e))
        runs = merged
        if not runs:
            break
        s0, s1 = runs[0]
        pre_level = med(cy[max(0, s0 - 12):s0]) if s0 >= 4 else base
        j = refine_onset(ct, cy, s0, pre_level)
        # A confirmable change needs at least 6 readings before its
        # onset spanning at least 10 days; an excursion without that
        # much history before it is noise, a glitch cluster or a
        # start-of-series transient, never the change itself.
        if j < 4 or (j >= 1 and ct[j - 1] - ct[0] < 7.0):
            for x in range(s0, s1 + 1):
                removed[x] = True
            continue
        pre_med = med(cy[:j]) if j >= 3 else base
        # The readings immediately after the onset must already be
        # elevated; if they sit at the pre level, the excursion was a
        # noise cluster, not the change.  But the refined onset can
        # sit a few readings before the excursion's own start on a
        # regime flicker: retry from the excursion start before
        # discarding the whole excursion.
        imm = cy[j:min(k, j + 8)]
        if imm and med(imm) - pre_med < LOG(1.08) and j < s0:
            j = s0
            pre_med = med(cy[:j]) if j >= 3 else base
            imm = cy[j:min(k, j + 8)]
        if imm and med(imm) - pre_med < LOG(1.08):
            for x in range(s0, s1 + 1):
                removed[x] = True
            continue
        # Recovery: the excursion first rises above the recovery
        # threshold (1.28x the pre level) and stays there at least
        # 3 readings (a one-reading noise blip above the threshold
        # is not a peak), then the smoothed level settles back under
        # it.  The peak and the recovery must belong to this
        # excursion: the peak within 30 days of the onset, the
        # recovery within 60 days of the peak.
        rec_th = pre_med + LOG(1.28)
        e = None
        scan = j
        while scan < k:
            p = None
            for x in range(scan, k):
                if curve[x] > rec_th:
                    p = x
                    break
            if p is None or ct[p] - ct[j] > 30.0:
                break
            cand = None
            for x in range(p + 1, k - 4):
                if med(curve[x:x + 5]) <= rec_th:
                    cand = x
                    break
            if cand is None or ct[cand] - ct[p] > 60.0:
                break
            if cand - p >= 3:
                e = cand
                break
            scan = cand
        p = None
        if e is not None and k - e >= 5:
            seg = cy[j:e]
            # The peak level is the segment's upper quartile: the
            # median over a smooth bump's whole width dilutes its
            # peak below the elevation the brief means.
            peak_med = (percentile(sorted(seg), 0.75) if seg
                        else pre_med)
            tail_med = med(cy[e:])
            is_spike = (
                peak_med - pre_med >= LOG(1.35)
                and tail_med - pre_med <= LOG(1.35)
                and (peak_med - tail_med >= LOG(1.25)
                     or (e - j >= 10
                         and peak_med - pre_med >= LOG(1.50))))
            if is_spike:
                # Restart transient: short, the smoothed level
                # is at its peak from the very first reading and
                # decays clearly; a genuine spike rises to its
                # peak first.  (Raw readings are too noisy for
                # an argmax test.)
                if e - j <= 10:
                    seg_curve = curve[j:e]
                    half = max(1, len(seg_curve) // 2)
                    if (seg_curve[0] >= max(seg_curve) - 1e-12
                            and med(seg_curve[half:])
                            < med(seg_curve[:half]) - LOG(1.15)):
                        for x in range(j, e):
                            removed[x] = True
                        continue
                return "spike_recovery", onset_time(ct, j)
            if peak_med - pre_med >= LOG(1.35) \
                    and tail_med - pre_med <= LOG(1.20):
                # A strong peak that settled back near the pre
                # level but matches no spike shape: a temporary
                # regime excursion.  (A tail at 1.2-1.35x is a
                # plateau, not a return: fall through instead.)
                # Skip it.  Never wipe a long stretch: it may hide
                # a genuine change.
                if e - j <= 40:
                    for x in range(j, e):
                        removed[x] = True
                else:
                    for x in range(s0, s1 + 1):
                        removed[x] = True
                continue
            # Otherwise fall through to the persistent-change
            # analysis with this same onset: a weak peak may be a
            # genuine small step, and a tail that stayed high was
            # never a recovery at all.
        # Persistent change to the end of the series.
        post_med = med(cy[j:])
        effect = post_med - pre_med
        if effect < LOG(1.15):
            for x in range(j, s1 + 1):
                removed[x] = True
            continue
        post_n = k - j
        post_span = ct[-1] - ct[j]
        # Rule C: a clear departure only at the very end, 2..5 elevated
        # readings, and the tail window under 7 days.
        if post_n <= 5:
            ot = onset_time(ct, j)
            pre_last = None
            for t in at:
                if t < ot:
                    pre_last = t
            first_tail = None
            for t in at:
                if t >= ot:
                    first_tail = t
                    break
            if pre_last is not None and first_tail is not None:
                tail_mid = 0.5 * (pre_last + first_tail)
                if at[-1] - tail_mid < 7.0:
                    return "insufficient_data", None
        elif post_n == 6 or post_span < 14.0:
            if effect < LOG(1.45):
                return "insufficient_data", None
        # Step or still rising?  A rise shows either a level that
        # keeps climbing into the last part of the post segment, or
        # a post segment whose own last quarter sits materially
        # above its first quarter (a two-stage rise whose final
        # stage is itself a step onto a plateau).
        post_curve = curve[j:]
        np_ = len(post_curve)
        sustained = False
        if np_ >= 12:
            seg_a = med(post_curve[np_ // 4:np_ // 2])
            seg_b = med(post_curve[3 * np_ // 4:])
            last30 = post_curve[int(0.7 * np_):]
            lh = med(last30[:len(last30) // 2])
            uh = med(last30[len(last30) // 2:])
            if (seg_b - seg_a >= LOG(1.20) and uh - lh >= LOG(1.04)) \
                    or seg_b - seg_a >= LOG(1.45):
                sustained = True
            if not sustained and np_ >= 16:
                # Two-stage rise: the first quarter of the post
                # segment is itself a flat plateau (not a ramp: its
                # own halves agree), and the last quarter sits
                # materially above it.
                q = max(3, np_ // 4)
                first_q = post_curve[:q]
                fh = max(1, len(first_q) // 2)
                if med(first_q[fh:]) - med(first_q[:fh]) <= LOG(1.10):
                    if med(post_curve[-q:]) - med(first_q) >= LOG(1.18):
                        sustained = True
        else:
            half = max(1, np_ // 2)
            if med(post_curve[half:]) - med(post_curve[:half]) >= LOG(1.25):
                sustained = True
        if sustained:
            # The onset of a rise is where the final climb leaves the
            # flat baseline: fit a kink over the curve, then bound it
            # by the envelope test: the climb must also leave the
            # highest level the pre-excursion curve ever reached.
            # The fit may range up to 15 days either side of the
            # refined onset (a reading count would mean nothing on
            # a dense series, where 15 readings span minutes).  A
            # rise can be straight in value space (concave in log
            # space) or straight in log space (accelerating in
            # value), so fit both spaces, raw and smoothed, and keep
            # the split whose post segment is most nearly a straight
            # line relative to its own scale.
            lo_idx = bisect_left(ct, ct[j] - 15.0)
            # A regime-switching pre history (wide spread) can put
            # the refined onset well before the real climb, so the
            # fit gets a wider forward window there; otherwise the
            # fit may only nudge the onset a few days later, never
            # skip a whole first stage.
            pre_sorted_all = sorted(curve[:s0]) if s0 >= 8 else []
            regime_like = (len(pre_sorted_all) >= 8
                           and percentile(pre_sorted_all, 0.90)
                           - percentile(pre_sorted_all, 0.10)
                           > LOG(1.25))
            hi_idx = bisect_right(
                ct, ct[j] + (20.0 if regime_like else 4.0))
            cv = [math.exp(y) for y in cy]
            curve_v = [math.exp(c) for c in curve]
            scale_v = med(cv[j:]) if j < k else 1.0
            if scale_v <= 0:
                scale_v = 1.0
            fj = j
            best_rel = None
            for vals, sc in ((cy, 1.0), (curve, 1.0),
                             (cv, scale_v), (curve_v, scale_v)):
                s_cand, rel = fit_rise_start(ct, vals, lo_idx,
                                             hi_idx, sc)
                if best_rel is None or rel < best_rel:
                    best_rel = rel
                    fj = s_cand
            if s0 >= 8:
                # Envelope bound, only when the pre history switches
                # between recurring levels (a wide spread): a clean
                # flat baseline needs no bound and the fit rules.
                pre_sorted = sorted(curve[:s0])
                spread = (percentile(pre_sorted, 0.90)
                          - percentile(pre_sorted, 0.10))
                if spread > LOG(1.25):
                    pre_max = max(curve[:s0])
                    env = None
                    for i in range(max(fj, s0), k):
                        if curve[i] > pre_max + LOG(1.18):
                            env = i
                            break
                    if env is not None and fj < env <= fj + 40:
                        fj = env
            return "sustained_rise", onset_time(ct, fj)
        return "step_stable", onset_time(ct, j)

    # No confirmed excursion: look for a gradual rise across the series.
    third = max(3, k // 3)
    a = med(curve[:third])
    b = med(curve[k // 3:2 * k // 3])
    c = med(curve[-third:])
    if c - a >= LOG(1.28) and b >= a + 0.25 * (c - a):
        j, _r = fit_rise_start(ct, curve, 0, k - 4, 1.0)
        return "sustained_rise", onset_time(ct, j)
    return "no_change", None


def fit_rise_start(ct, vals, lo, hi, scale):
    """Split point in [lo, hi] minimising the two-segment linear
    (kink) fit error on vals against time, via prefix sums.  Returns
    (split, relative RMSE of the post segment's line fit): the RMSE
    divided by scale, so a log-space fit (scale 1) and a value-space
    fit (scale = typical value) can be compared fairly."""
    k = len(vals)
    curve = vals
    px = [0.0] * (k + 1)
    py = [0.0] * (k + 1)
    pxx = [0.0] * (k + 1)
    pxy = [0.0] * (k + 1)
    pyy = [0.0] * (k + 1)
    for i in range(k):
        x = ct[i]
        y = curve[i]
        px[i + 1] = px[i] + x
        py[i + 1] = py[i] + y
        pxx[i + 1] = pxx[i] + x * x
        pxy[i + 1] = pxy[i] + x * y
        pyy[i + 1] = pyy[i] + y * y

    def flat_sse(a, b):
        n = b - a
        if n < 1:
            return 0.0
        sy = py[b] - py[a]
        syy = pyy[b] - pyy[a]
        return syy - sy * sy / n

    def lin_sse(a, b):
        n = b - a
        if n < 2:
            return 0.0
        sx = px[b] - px[a]
        sy = py[b] - py[a]
        sxx = pxx[b] - pxx[a]
        sxy = pxy[b] - pxy[a]
        syy = pyy[b] - pyy[a]
        denom = n * sxx - sx * sx
        if denom <= 0:
            return flat_sse(a, b)
        slope = (n * sxy - sx * sy) / denom
        inter = (sy - slope * sx) / n
        return syy - inter * sy - slope * sxy

    lo = max(4, lo)
    hi = min(k - 4, hi)
    if hi <= lo:
        j0 = max(0, min(k - 1, lo))
        return j0, 0.0
    best_j = lo
    best_cost = None
    step = max(1, (hi - lo) // 200)
    for j in range(lo, hi + 1, step):
        cost = lin_sse(0, j) + lin_sse(j, k)
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best_j = j
    for j in range(max(lo, best_j - step), min(hi, best_j + step) + 1):
        cost = lin_sse(0, j) + lin_sse(j, k)
        if cost < best_cost:
            best_cost = cost
            best_j = j
    n_post = k - best_j
    rel = math.sqrt(max(0.0, lin_sse(best_j, k)) / max(1, n_post)) / scale
    return best_j, rel


def solve(times, values):
    label, onset = classify(times, values)
    if onset is not None:
        onset = round(float(onset), 4)
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    files = []
    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        files = [sys.argv[1]]
        in_dir = os.path.dirname(os.path.abspath(sys.argv[1]))
    elif os.path.isdir(in_dir):
        files = [os.path.join(in_dir, f) for f in sorted(os.listdir(in_dir))
                 if f.endswith(".in")]
    os.makedirs(out_dir, exist_ok=True)
    for path in files:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.loads(fh.readline())
        ans = solve(data["timestamps"], data["values"])
        stem = os.path.splitext(os.path.basename(path))[0]
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(ans) + "\n")


if __name__ == "__main__":
    main()
