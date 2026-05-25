import numpy as np
from scipy import ndimage as ndi

# --- Constants ---
BG_TOL = 40
LABEL_BG, LABEL_BALL, LABEL_CAR = 0, 1, 2
PALETTE = np.array([[0, 0, 0], [0, 255, 0], [255, 0, 0]], dtype=np.uint8)


def build_label(
    rgb: np.ndarray,
    mask_img: np.ndarray,
    bg_tol: int = BG_TOL,
    ball_close_iters: int = 5,
    ball_dilate_iters: int = 2,
    car_close_iters: int = 20,
    min_car_component_px: int = 500,
    max_cars: int = 4,
) -> np.ndarray:
    """Return an HxW uint8 label map with values in {0=bg, 1=ball, 2=car}."""
    r_i = rgb.astype(np.int16)
    m_i = mask_img.astype(np.int16)

    # Auto-detect background colour
    bg_ref = np.median(m_i[:5, :5].reshape(-1, 3), axis=0)
    bg = np.abs(m_i - bg_ref).max(axis=-1) <= bg_tol
    fg = ~bg

    # --- BALL DETECTION ---
    mask_greenness = m_i[..., 1] - np.maximum(m_i[..., 0], m_i[..., 2])
    rgb_greenness = r_i[..., 1] - np.maximum(r_i[..., 0], r_i[..., 2])

    is_green_in_mask = mask_greenness > 15
    became_greener = (mask_greenness - rgb_greenness) > 15

    ball_seed = fg & is_green_in_mask & became_greener

    ball = ndi.binary_closing(ball_seed, iterations=ball_close_iters)
    ball = ndi.binary_fill_holes(ball)

    if ball_dilate_iters > 0:
        ball = ndi.binary_dilation(ball, iterations=ball_dilate_iters)

    # ENFORCE CONSTRAINT: Exactly 1 Ball
    lbl_ball, n_ball = ndi.label(ball)
    if n_ball > 1:
        sizes = np.bincount(lbl_ball.ravel())
        sizes[0] = 0
        largest_ball_label = sizes.argmax()
        ball = lbl_ball == largest_ball_label

    # --- CAR DETECTION ---
    car_seed = fg & ~ball

    # 1. FIX FOR THE BORDER LINES
    pad_w = car_close_iters + 2
    car = np.pad(car_seed, pad_width=pad_w, mode="edge")

    if car_close_iters > 0:
        car = ndi.binary_closing(car, iterations=car_close_iters)

    car = car[pad_w:-pad_w, pad_w:-pad_w]

    # 2. FIX FOR WHITE BUMPERS/TIRES
    car = np.pad(car, pad_width=((0, 1), (0, 0)), mode="constant", constant_values=True)
    car = ndi.binary_fill_holes(car)
    car = car[:-1, :]

    # 3. Ensure the car smoothing didn't accidentally bleed over the ball
    car = car & ~ball

    # ENFORCE CONSTRAINT: Max Cars + Minimum Size
    lbl_car, n_car = ndi.label(car)
    if n_car > 0:
        sizes = np.bincount(lbl_car.ravel())
        sizes[0] = 0

        valid_labels = np.where(sizes >= min_car_component_px)[0]
        valid_labels_sorted = sorted(valid_labels, key=lambda x: sizes[x], reverse=True)
        kept_labels = valid_labels_sorted[:max_cars]

        car = np.isin(lbl_car, kept_labels)
    else:
        car = np.zeros_like(car)

    label = np.zeros(rgb.shape[:2], dtype=np.uint8)
    label[ball] = LABEL_BALL
    label[car] = LABEL_CAR
    return label
