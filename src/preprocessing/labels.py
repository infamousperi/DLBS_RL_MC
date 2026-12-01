import numpy as np
from scipy import ndimage as ndi

BACKGROUND, BALL, CAR = 0, 1, 2
LABEL_COLORS = np.array([[0, 0, 0], [0, 255, 0], [255, 0, 0]], dtype=np.uint8)
NATIVE_AREA = 1440 * 2560

BACKGROUND_TOLERANCE = 6
HALFTONE_GAP = 6
BALL_HUE = (95.0, 150.0)
BALL_MIN_SATURATION = 0.25
BALL_MIN_GREENNESS = 15
BALL_MIN_BRIGHTNESS = 0.42
MIN_OUTLINE_ON_SHAPE = 0.5
MIN_GREEN_FILL = 0.8
MAX_BACKGROUND_IN_SHAPE = 0.15
MIN_VISIBLE_SHARE = 0.05
GAIN_BLUR_SIGMA = 1.5
MIN_GREEN_GAIN = 15.0
GREEN_GAIN_FRACTION = 0.35
GLOW_MIN_VALUE = 235
GLOW_MIN_SATURATION = 0.15
GLOW_MIN_BALL_SURROUND = 0.5


def background_mask(mask_render, tolerance=BACKGROUND_TOLERANCE):
    m = mask_render.astype(np.int16)
    corners = np.concatenate([m[:4, :4], m[:4, -4:], m[-4:, :4], m[-4:, -4:]]).reshape(-1, 3)
    return np.abs(m - np.median(corners, axis=0)).max(axis=-1) <= tolerance


def foreground_mask(mask_render, tolerance=BACKGROUND_TOLERANCE, halftone_gap=HALFTONE_GAP):
    """Non-background pixels with the gaps between the halftone dots closed (white paint can match the background)."""
    objects = ~background_mask(mask_render, tolerance)
    pad = halftone_gap + 1
    closed = ndi.binary_closing(np.pad(objects, pad, mode="edge"), structure=np.ones((3, 3), bool),
                                iterations=(halftone_gap + 1) // 2)
    return closed[pad:-pad, pad:-pad] | objects


def hue_saturation(image):
    x = image.astype(np.float32) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    high, low = x.max(axis=-1), x.min(axis=-1)
    delta = high - low
    safe = np.where(delta > 0, delta, 1.0)
    hue = np.where(high == r, ((g - b) / safe) % 6, np.where(high == g, (b - r) / safe + 2, (r - g) / safe + 4))
    hue = np.where(delta > 0, hue * 60.0, 0.0)
    saturation = np.where(high > 0, delta / np.where(high > 0, high, 1.0), 0.0)
    return hue, saturation


def ball_green_pixels(mask_render, foreground):
    m = mask_render.astype(np.int16)
    greenness = m[..., 1] - np.maximum(m[..., 0], m[..., 2])
    hue, saturation = hue_saturation(mask_render)
    in_hue = (hue >= BALL_HUE[0]) & (hue <= BALL_HUE[1])
    return foreground & (greenness > BALL_MIN_GREENNESS) & in_hue & (saturation >= BALL_MIN_SATURATION)


def _normalise(points):
    centre = points.mean(axis=0)
    scale = float(np.abs(points - centre).max()) or 1.0
    return (points - centre) / scale, centre, scale


def fit_conic(points, shape):
    """Least-squares circle or ellipse through (y, x) points; coefficients (a, b, c, d, e, f) of
    a*x^2 + b*x*y + c*y^2 + d*x + e*y + f = 0, or None if the result is not an ellipse."""
    p, centre, scale = _normalise(points.astype(np.float64))
    y, x = p[:, 0], p[:, 1]
    if shape == "circle":
        v = np.linalg.svd(np.column_stack([x ** 2 + y ** 2, x, y, np.ones_like(x)]))[2][-1]
        coef = np.array([v[0], 0.0, v[0], v[1], v[2], v[3]])
    else:
        coef = np.linalg.svd(np.column_stack([x ** 2, x * y, y ** 2, x, y, np.ones_like(x)]))[2][-1]
    a, b, c, d, e, f = coef
    if b * b - 4 * a * c >= 0:
        return None
    cy, cx = centre
    a2, b2, c2 = a / scale ** 2, b / scale ** 2, c / scale ** 2
    d2 = d / scale - 2 * a2 * cx - b2 * cy
    e2 = e / scale - 2 * c2 * cy - b2 * cx
    f2 = f - d / scale * cx - e / scale * cy + a2 * cx ** 2 + b2 * cx * cy + c2 * cy ** 2
    return np.array([a2, b2, c2, d2, e2, f2])


def conic_centre_and_axes(coef):
    a, b, c, d, e, f = coef
    quadratic = np.array([[a, b / 2], [b / 2, c]])
    try:
        cx, cy = np.linalg.solve(quadratic, [-d / 2, -e / 2])
    except np.linalg.LinAlgError:
        return None
    squared_axes = -(f + d * cx / 2 + e * cy / 2) / np.linalg.eigvalsh(quadratic)
    if np.any(squared_axes <= 0):
        return None
    axes = np.sqrt(squared_axes)
    return {"cy": float(cy), "cx": float(cx), "major": float(axes.max()), "minor": float(axes.min())}


def distance_to_conic(coef, points):
    a, b, c, d, e, f = coef
    y, x = points[:, 0].astype(np.float64), points[:, 1].astype(np.float64)
    value = a * x * x + b * x * y + c * y * y + d * x + e * y + f
    gradient = np.hypot(2 * a * x + b * y + d, b * x + 2 * c * y + e)
    return np.abs(value) / np.maximum(gradient, 1e-12)


def _outline_tolerance(geometry):
    return max(2.5, 0.03 * geometry["minor"])


def ransac_fit_outline(points, rng, shape, iterations=300):
    """Circle or ellipse that most outline points lie on; inliers is the share of points on it."""
    sample_size = 3 if shape == "circle" else 5
    if len(points) < 12:
        return None
    best, best_count = None, 0
    for _ in range(iterations):
        coef = fit_conic(points[rng.choice(len(points), sample_size, replace=False)], shape)
        if coef is None:
            continue
        geometry = conic_centre_and_axes(coef)
        if geometry is None or geometry["minor"] < 2 or geometry["minor"] / geometry["major"] < 0.5:
            continue
        count = int((distance_to_conic(coef, points) <= _outline_tolerance(geometry)).sum())
        if count > best_count:
            best, best_count = coef, count
    if best is None or best_count < 12:
        return None
    on_shape = distance_to_conic(best, points) <= _outline_tolerance(conic_centre_and_axes(best))
    coef = fit_conic(points[on_shape], shape)
    geometry = None if coef is None else conic_centre_and_axes(coef)
    if geometry is None or geometry["minor"] / geometry["major"] < 0.5:
        coef, geometry = best, conic_centre_and_axes(best)
    inliers = float((distance_to_conic(coef, points) <= _outline_tolerance(geometry)).mean())
    return {"conic": coef, "shape": shape, **geometry, "inliers": inliers}


def _conic_value_and_distance(image_shape, fit):
    a, b, c, d, e, f = fit["conic"]
    y, x = np.mgrid[: image_shape[0], : image_shape[1]].astype(np.float32)
    value = a * x * x + b * x * y + c * y * y + d * x + e * y + f
    gradient = np.hypot(2 * a * x + b * y + d, b * x + 2 * c * y + e)
    return value, np.abs(value) / np.maximum(gradient, 1e-12)


def inside_conic(image_shape, fit, margin=1.0):
    a, b, c, d, e, f = fit["conic"]
    value, distance = _conic_value_and_distance(image_shape, fit)
    cx, cy = fit["cx"], fit["cy"]
    centre_sign = np.sign(a * cx ** 2 + b * cx * cy + c * cy ** 2 + d * cx + e * cy + f)
    inside = value * centre_sign >= 0
    if margin > 0:
        inside |= distance <= margin
    return inside


def green_gain_map(rgb, mask_render, foreground, sigma=GAIN_BLUR_SIGMA):
    """How much greener each pixel of the mask render is than predicted from the game frame.
    The prediction is an affine colour map fitted on all non-green foreground pixels (the cars keep
    their colours, only the ball got a green skin). None if there are too few pixels to fit it."""
    game = ndi.gaussian_filter(rgb.astype(np.float32), (sigma, sigma, 0))
    render = ndi.gaussian_filter(mask_render.astype(np.float32), (sigma, sigma, 0))
    fit_pixels = np.flatnonzero(ndi.binary_erosion(foreground & ~ball_green_pixels(mask_render, foreground),
                                                   iterations=2))
    if len(fit_pixels) < 200:
        return None
    fit_pixels = np.random.default_rng(0).choice(fit_pixels, min(len(fit_pixels), 50_000), replace=False)
    design = np.c_[game.reshape(-1, 3)[fit_pixels], np.ones(len(fit_pixels))]
    weights, *_ = np.linalg.lstsq(design, render.reshape(-1, 3)[fit_pixels], rcond=None)
    residual = render - (game @ weights[:3] + weights[3])
    return residual[..., 1] - 0.5 * (residual[..., 0] + residual[..., 2])


def unchanged_ball_details(unchanged, ball_shape, clearly_outside):
    """Unchanged pixels in the ball shape that are not connected to a car reaching clearly outside it."""
    regions, _ = ndi.label(unchanged)
    car_regions = np.unique(regions[unchanged & clearly_outside])
    return ball_shape & unchanged & ~np.isin(regions, car_regions[car_regions > 0])


def glowing_ball_lights(rgb, ball, foreground, ball_shape, scale):
    """Bright, saturated patches in the ball shape that are at least half surrounded by ball."""
    _, saturation = hue_saturation(rgb)
    glow = (rgb.max(axis=-1) >= GLOW_MIN_VALUE) & (saturation >= GLOW_MIN_SATURATION) & ball_shape & foreground & ~ball
    patches, _ = ndi.label(glow)
    lights = np.zeros_like(ball)
    for k, (sy, sx) in enumerate(ndi.find_objects(patches), start=1):
        sy = slice(max(0, sy.start - 8), sy.stop + 8)
        sx = slice(max(0, sx.start - 8), sx.stop + 8)
        patch = patches[sy, sx] == k
        if patch.sum() < max(15 * scale, 3):
            continue
        ring = ndi.binary_dilation(patch, iterations=5) & ~patch & foreground[sy, sx]
        if ring.sum() and (ring & ball[sy, sx]).sum() / ring.sum() >= GLOW_MIN_BALL_SURROUND:
            lights[sy, sx] |= ndi.binary_dilation(patch, iterations=3) & foreground[sy, sx] & ball_shape[sy, sx]
    return lights


def _candidate_summary(candidate):
    fit = candidate["fit"]
    return {
        "shape": fit["shape"],
        "centre": (round(fit["cy"], 1), round(fit["cx"], 1)),
        "axes": (round(fit["major"], 1), round(fit["minor"], 1)),
        "inliers": round(fit["inliers"], 3),
        **{key: round(float(candidate[key]), 3) for key in ("fill", "visible", "bg_frac", "spill", "score")},
    }


def _ball_candidates(mask_render, foreground, green, min_ball_px, rng):
    h, w = foreground.shape
    scale = (h * w) / NATIVE_AREA
    blobs, n_blobs = ndi.label(ndi.binary_fill_holes(ndi.binary_closing(green, iterations=3) & foreground))
    sizes = np.bincount(blobs.ravel())
    touches_background = ndi.binary_dilation(~foreground)
    away_from_border = np.zeros_like(foreground)
    away_from_border[2:-2, 2:-2] = True
    non_green = foreground & ~green
    non_green_regions, _ = ndi.label(non_green)
    brightness = mask_render.max(axis=-1) / 255.0

    for k, (sy, sx) in enumerate(ndi.find_objects(blobs), start=1):
        if sizes[k] < max(min_ball_px * scale, 8):
            continue
        blob = blobs[sy, sx] == k
        if np.median(brightness[sy, sx][blob & green[sy, sx]]) < BALL_MIN_BRIGHTNESS:
            continue
        outline = blob & ~ndi.binary_erosion(blob) & touches_background[sy, sx] & away_from_border[sy, sx]
        points = np.argwhere(outline) + [sy.start, sx.start]
        if len(points) > 1500:
            points = points[rng.choice(len(points), 1500, replace=False)]
        circle = ransac_fit_outline(points, rng, "circle")
        ellipse = ransac_fit_outline(points, rng, "ellipse") if len(points) >= 40 else None
        fit = circle
        if ellipse is not None and (circle is None or (ellipse["inliers"] >= circle["inliers"] + 0.1
                                                       and ellipse["major"] <= 1.5 * circle["major"])):
            fit = ellipse
        if fit is None or fit["major"] > max(h, w):
            continue
        shape = inside_conic((h, w), fit)
        if not shape.any():
            continue
        grown = inside_conic((h, w), fit, margin=max(3.0, 0.04 * fit["minor"]))
        reaching_out = np.unique(non_green_regions[non_green & ~grown])
        in_front = np.isin(non_green_regions, reaching_out[reaching_out > 0]) & grown
        visible = shape & ~in_front
        fill = float((green & visible).sum() / max(visible.sum(), 1))
        bg_frac = float((shape & ~foreground).sum() / shape.sum())
        spill = float(((blobs == k) & ~inside_conic((h, w), fit, margin=3.0)).sum() / sizes[k])
        visible_share = float(visible.sum() / shape.sum())
        yield {
            "fit": fit, "fill": fill, "visible": visible_share, "bg_frac": bg_frac, "spill": spill,
            "score": fit["inliers"] * fill * (1.0 - bg_frac) * (1.0 - spill) * np.sqrt(visible_share),
            "grown": grown, "in_front": in_front, "blob": blobs == k,
            "accepted": (fit["inliers"] >= MIN_OUTLINE_ON_SHAPE and fill >= MIN_GREEN_FILL
                         and bg_frac <= MAX_BACKGROUND_IN_SHAPE and visible_share >= MIN_VISIBLE_SHARE),
        }


def _notches_in_ball(ball, grown, foreground, fit):
    """Background gaps that cut into the ball from its edge, closed inside the fitted shape."""
    ys, xs = np.nonzero(grown)
    pad = 12
    sy = slice(max(0, ys.min() - pad), ys.max() + pad + 1)
    sx = slice(max(0, xs.min() - pad), xs.max() + pad + 1)
    radius = max(2, int(round(0.04 * fit["minor"])))
    closed = ndi.binary_closing(np.pad(ball[sy, sx], radius), iterations=radius)[radius:-radius, radius:-radius]
    notches = np.zeros_like(ball)
    notches[sy, sx] = ndi.binary_fill_holes(closed) & grown[sy, sx] & ~foreground[sy, sx]
    return notches


def detect_ball(mask_render, foreground, rgb=None, min_ball_px=20, seed=0):
    """Ball pixels and diagnostics. A circle or ellipse is fitted to the outline of each bright green
    blob where it touches the background; the best accepted fit is the ball. Inside the shape, the
    colour change against the game frame separates the ball from cars in front of it."""
    h, w = foreground.shape
    scale = (h * w) / NATIVE_AREA
    green = ball_green_pixels(mask_render, foreground)
    info = {"found": False, "green_px": int(green.sum())}
    empty = np.zeros_like(foreground)
    candidates = list(_ball_candidates(mask_render, foreground, green, min_ball_px, np.random.default_rng(seed)))
    accepted = [c for c in candidates if c["accepted"]]
    if not accepted:
        if candidates:
            info["rejected"] = _candidate_summary(max(candidates, key=lambda c: c["score"]))
        return empty, info

    best = max(accepted, key=lambda c: c["score"])
    fit, grown = best["fit"], best["grown"]
    info.update(found=True, **_candidate_summary(best))
    interior = inside_conic((h, w), fit, margin=0.0) & (_conic_value_and_distance((h, w), fit)[1] > max(3.0, 0.04 * fit["minor"]))
    solid_holes = interior & ~foreground
    gain = None if rgb is None else green_gain_map(rgb, mask_render, foreground)
    if gain is None:
        info["method"] = "shape only"
        ball = (grown & ~best["in_front"] & foreground) | best["blob"] | solid_holes
        return ball | _notches_in_ball(ball, grown, foreground, fit), info

    level = float(np.median(gain[grown & green]))
    changed = foreground & (gain > max(MIN_GREEN_GAIN, GREEN_GAIN_FRACTION * level))
    unchanged = foreground & ~changed
    clearly_outside = ~inside_conic((h, w), fit, margin=max(6.0, 0.08 * fit["minor"]))
    ball = (grown & changed) | unchanged_ball_details(unchanged, grown, clearly_outside) | (best["blob"] & changed)
    ball |= glowing_ball_lights(rgb, ball, foreground, grown, scale)
    thin_outline = unchanged & ~ndi.binary_opening(unchanged, iterations=2)
    ball |= thin_outline & (ndi.distance_transform_edt(~ball) <= max(4.0, 0.05 * fit["minor"]))
    ball |= solid_holes | (ndi.binary_fill_holes(ball) & ~foreground)
    ball |= _notches_in_ball(ball, grown, foreground, fit)
    info.update(method="colour change", change_level=round(level, 1))
    return ball, info


def build_label(mask_render, rgb=None, min_car_px=25, return_info=False):
    """Label map (0 background, 1 ball, 2 car): the ball from detect_ball, every other foreground pixel is car.
    Cars keep only foreground pixels of the mask render (activated pixels and gaps between halftone dots);
    background-coloured holes deep inside the fitted ball shape are ball, because the ball is solid."""
    h, w = mask_render.shape[:2]
    scale = (h * w) / NATIVE_AREA
    foreground = foreground_mask(mask_render)
    ball, info = detect_ball(mask_render, foreground, rgb)

    car = foreground & ~ball
    if ball.any():
        car_regions, _ = ndi.label(car)
        near_ball = ndi.distance_transform_edt(~ball) <= max(4.0, 0.05 * info["axes"][1])
        far_regions = np.unique(car_regions[car & ~near_ball])
        ball_outline = car & ~np.isin(car_regions, far_regions)
        ball |= ball_outline
        car &= ~ball_outline
    car_regions, n_regions = ndi.label(car)
    if n_regions:
        large_enough = np.nonzero(np.bincount(car_regions.ravel()) >= max(min_car_px * scale, 4))[0]
        car = np.isin(car_regions, large_enough[large_enough > 0])
    ball |= ndi.binary_fill_holes(ball) & ~car

    label = np.zeros((h, w), dtype=np.uint8)
    label[car & foreground] = CAR
    label[ball] = BALL
    return (label, info) if return_info else label
