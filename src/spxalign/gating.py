def route(q, base, levels, mode):
    if not levels:
        return base
    floor, mid, peak = levels
    # quieter, high dynamic range speech: retain learned residual
    soft = peak <= -35 and peak - floor >= 30
    if mode == "adaptive":
        soft = peak - floor < 22 or (
            peak <= -33 and (peak - floor >= 30 or floor <= -65)
        )
        mode = "pause"
    out = []
    for j, (z, b) in enumerate(zip(q, base)):
        if not b or not z:
            out.append(b)
            continue
        pause = not j or not base[j - 1] or b[0] - base[j - 1][1] > 0.1
        a, e = b
        if soft:
            a, e = z
        elif mode == "pause" and pause:
            a += 0.005
        elif mode == "dense" and not pause:
            a = z[0]
        elif mode == "softend":
            e = z[1]
        out.append([a, e] if e - a >= 0.005999 else b)
    return out


def apply(wave, language, refined, baseline):
    """16 kHz mono float audio. Use protected baseline for zh and mixed."""
    if language != "en":
        return baseline
    import numpy as np

    x = np.asarray(wave, dtype=float)
    if x.ndim != 1 or len(x) < 320:
        return baseline
    levels = 10 * np.log10(
        1e-10 + (x[: len(x) // 320 * 320].reshape(-1, 320) ** 2).mean(1)
    )
    return route(
        refined, baseline, np.percentile(levels, [10, 50, 90]).tolist(), "adaptive"
    )
