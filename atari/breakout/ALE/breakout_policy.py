# breakout_policy.py
import numpy as np


def cell_index(c: int, y: int, x: int) -> int:
    """Map (channel, row, col) to flat index under Channel-Major (C, H, W) order."""
    return c * 256 + y * 16 + x


def _max_pool_16x16(mask: np.ndarray) -> np.ndarray:
    """Downsample a boolean/float mask of shape (H, W) into a (16, 16) binary float32 grid."""
    h, w = mask.shape
    grid = np.zeros((16, 16), dtype=np.float32)
    ys = np.linspace(0, h, 17, dtype=int)
    xs = np.linspace(0, w, 17, dtype=int)
    for r in range(16):
        for c in range(16):
            sub = mask[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
            if np.any(sub):
                grid[r, c] = 1.0
    return grid


def _splat_point_16x16(fx: float, fy: float) -> np.ndarray:
    """Bilinearly splat a single continuous (fx, fy) in [0, 15] onto a (16, 16) unit-mass grid."""
    grid = np.zeros((16, 16), dtype=np.float32)
    fx = float(np.clip(fx, 0.0, 15.0))
    fy = float(np.clip(fy, 0.0, 15.0))
    y0 = int(np.floor(fy))
    x0 = int(np.floor(fx))
    y1 = min(15, y0 + 1)
    x1 = min(15, x0 + 1)
    wy = fy - y0
    wx = fx - x0
    grid[y0, x0] += (1.0 - wy) * (1.0 - wx)
    grid[y0, x1] += (1.0 - wy) * wx
    grid[y1, x0] += wy * (1.0 - wx)
    grid[y1, x1] += wy * wx
    return grid


def _bilinear_centroid_16x16(mask: np.ndarray, default_y: float = None):
    """
    Encode an object's exact sub-pixel centroid into a (16, 16) grid via bilinear splatting.
    Preserves unit mass (sum == 1.0) for boolean presence gates while giving
    zero-quantization-error continuous (x, y) coordinates to linear W1 ramps.
    """
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros((16, 16), dtype=np.float32), None, None

    h, w = mask.shape
    mean_y = float(np.mean(ys))
    mean_x = float(np.mean(xs))

    fy = float(np.clip(mean_y * 15.0 / max(1, h - 1), 0.0, 15.0))
    fx = float(np.clip(mean_x * 15.0 / max(1, w - 1), 0.0, 15.0))
    if default_y is not None:
        fy = float(np.clip(default_y, 0.0, 15.0))

    return _splat_point_16x16(fx, fy), fx, fy


def _project_reflected_landing_x(
    bx_f: float,
    by_f: float,
    vx: float,
    vy: float,
    paddle_row: float = 14.5,
    max_slope: float = 3.0,
) -> float:
    """
    Project the ball's exact wall-reflected landing X at the paddle impact row.
    Uses a triangle-wave reflection across playfield walls [0.0, 15.0].
    """
    if vy <= 0.15 or by_f >= paddle_row or abs(vx) > 6.0:
        return bx_f

    slope = vx / vy
    if abs(slope) > max_slope:
        slope = float(np.clip(slope, -max_slope, max_slope))

    raw_x = bx_f + slope * (paddle_row - by_f)
    # Triangle-wave reflection on [0.0, 15.0] (period = 30.0)
    m = raw_x % 30.0
    return float(m if m <= 15.0 else 30.0 - m)


def preprocess_obs(rgb_obs: np.ndarray, prev_state: dict = None):
    """
    Convert raw ALE RGB observation (210, 160, 3) into flattened (1024,) float32 vector.
    v14a (Isolated A/B test on v12):
      - Identical to v12 (135.93 100-ep mean / 408 max) in every parameter and weight.
      - Single isolated change: upward center-bias strengthened from (0.65 / 0.35)
        to (0.55 * bx_f + 0.45 * 7.5).
    """
    obs = np.asarray(rgb_obs, dtype=np.uint8)
    playfield = obs[32:196, 8:152, :]  # shape (164, 144, 3)

    r = playfield[:, :, 0]
    g = playfield[:, :, 1]
    b = playfield[:, :, 2]

    is_red_ball_paddle = (r > 185) & (g < 85) & (b < 85)
    is_colored = ((r > 50) | (g > 50) | (b > 50)) & ~((r == g) & (g == b))

    paddle_region = np.zeros_like(is_red_ball_paddle)
    paddle_region[156:162, :] = is_red_ball_paddle[156:162, :]

    brick_region = np.zeros_like(is_colored)
    brick_region[24:90, :] = is_colored[24:90, :]

    # Isolate 2x4 ball across full playfield (0..156) while filtering out 8-pixel-wide red bricks
    ball_candidates = is_red_ball_paddle[0:156, :].copy()
    w = ball_candidates.shape[1]
    run5 = (
        ball_candidates[:, 0:w - 4]
        & ball_candidates[:, 1:w - 3]
        & ball_candidates[:, 2:w - 2]
        & ball_candidates[:, 3:w - 1]
        & ball_candidates[:, 4:w]
    )
    wide_red = np.zeros_like(ball_candidates)
    for shift in range(5):
        wide_red[:, shift:w - 4 + shift] |= run5

    ball_region = np.zeros_like(is_red_ball_paddle)
    ball_region[0:156, :] = ball_candidates & (~wide_red)

    ch0_paddle, px_f, _ = _bilinear_centroid_16x16(paddle_region, default_y=15.0)
    ch1_bricks = _max_pool_16x16(brick_region)
    raw_ball_grid, bx_f, by_f = _bilinear_centroid_16x16(ball_region)

    if prev_state is None or "ball_grid" not in prev_state:
        ch3_trail = np.zeros((16, 16), dtype=np.float32)
        pbx_f, pby_f = None, None
        p2bx_f, p2by_f = None, None
        last_target_x = None
        last_vx = None
    else:
        ch3_trail = prev_state["ball_grid"].astype(np.float32).copy()
        pbx_f = prev_state.get("ball_x_f", None)
        pby_f = prev_state.get("ball_y_f", None)
        p2bx_f = prev_state.get("prev_ball_x_f", None)
        p2by_f = prev_state.get("prev_ball_y_f", None)
        last_target_x = prev_state.get("last_target_x", None)
        last_vx = prev_state.get("last_vx", None)

    missed_count = 0 if prev_state is None else int(prev_state.get("missed_count", 0))
    held_flicker = False
    if np.sum(raw_ball_grid) < 0.5:
        missed_count += 1
        prev_y = prev_state.get("ball_y_f", 15.0) if prev_state is not None else 15.0
        max_hold = 2 if (prev_y is not None and prev_y < 7.0) else 1
        if (
            missed_count <= max_hold
            and prev_state is not None
            and np.sum(prev_state.get("ball_grid", 0)) > 0.5
            and (prev_y is not None and prev_y < 13.0)
        ):
            held_flicker = True
            raw_ball_grid = prev_state["ball_grid"].astype(np.float32).copy()
            ch3_trail = prev_state.get("prev_ball_grid", raw_ball_grid).astype(np.float32).copy()
            bx_f = prev_state.get("ball_x_f", None)
            by_f = prev_state.get("ball_y_f", None)
            pbx_f = prev_state.get("prev_ball_x_f", None)
            pby_f = prev_state.get("prev_ball_y_f", None)
            p2bx_f = prev_state.get("prev2_ball_x_f", None)
            p2by_f = prev_state.get("prev2_ball_y_f", None)
        else:
            last_target_x = None
            last_vx = None
    else:
        missed_count = 0

    if bx_f is not None and by_f is not None and pbx_f is not None and pby_f is not None:
        vx1 = bx_f - pbx_f
        vy1 = by_f - pby_f

        moving_up = (vy1 < -0.05)
        vx_flipped = (last_vx is not None and abs(vx1) > 0.05 and (vx1 * last_vx < -0.02))

        if moving_up:
            # Candidate A: stronger center-biased shadowing while moving upward (0.55 / 0.45)
            target_x_f = 0.55 * bx_f + 0.45 * 7.5
            new_last_target_x = None
        elif by_f >= 14.5:
            target_x_f = bx_f
            new_last_target_x = None
        elif vy1 > 0.15:
            use_secant = False
            first_after_bounce = (last_target_x is None)
            if (not held_flicker) and (p2bx_f is not None) and (p2by_f is not None):
                vx_prev = pbx_f - p2bx_f
                vy_prev = pby_f - p2by_f
                same_vx_dir = (vx1 * vx_prev >= -0.02)
                if vy_prev >= -0.02 and (vy1 + vy_prev) > 0.25 and same_vx_dir:
                    use_secant = True

            if use_secant:
                vx_use = bx_f - p2bx_f
                vy_use = by_f - p2by_f
                slope_cap = 3.0
            else:
                vx_use = vx1
                vy_use = vy1
                slope_cap = 1.5 if first_after_bounce else 3.0

            target_x_f = _project_reflected_landing_x(
                bx_f, by_f, vx_use, vy_use, paddle_row=14.5, max_slope=slope_cap
            )
            new_last_target_x = target_x_f
        else:
            if (last_target_x is not None) and (not vx_flipped):
                target_x_f = last_target_x
                new_last_target_x = last_target_x
            else:
                target_x_f = bx_f
                new_last_target_x = None

        if abs(vx1) > 0.05:
            new_last_vx = vx1
        elif moving_up:
            new_last_vx = None
        else:
            new_last_vx = last_vx

        ch2_ball = _splat_point_16x16(target_x_f, by_f)
    else:
        target_x_f = bx_f
        new_last_target_x = None
        new_last_vx = None
        ch2_ball = raw_ball_grid

    new_prev_state = {
        "ball_grid": raw_ball_grid.copy(),
        "prev_ball_grid": ch3_trail.copy(),
        "missed_count": missed_count,
        "ball_x_f": bx_f,
        "ball_y_f": by_f,
        "prev_ball_x_f": pbx_f,
        "prev_ball_y_f": pby_f,
        "prev2_ball_x_f": p2bx_f,
        "prev2_ball_y_f": p2by_f,
        "last_target_x": new_last_target_x,
        "last_vx": new_last_vx,
        "target_x_f": target_x_f,
        "ball_x": int(round(bx_f)) if bx_f is not None else None,
        "ball_y": int(round(by_f)) if by_f is not None else None,
        "prev_ball_x": int(round(pbx_f)) if pbx_f is not None else None,
        "prev_ball_y": int(round(pby_f)) if pby_f is not None else None,
        "paddle_x": int(round(px_f)) if px_f is not None else None,
    }

    tensor = np.stack([ch0_paddle, ch1_bricks, ch2_ball, ch3_trail], axis=0).astype(np.float32)
    obs_flat = tensor.reshape(1024)
    return obs_flat, new_prev_state


def build_weights() -> dict:
    """
    Construct hand-authored MLP weights for ALE/Breakout-v5 (v14a: exact v12 weights).
    Architecture: 1024 -> 64 (tanh) -> 32 (tanh) -> 4 (logits).
    """
    W1 = np.zeros((1024, 64), dtype=np.float32)
    b1 = np.zeros((64,), dtype=np.float32)

    W2 = np.zeros((64, 32), dtype=np.float32)
    b2 = np.zeros((32,), dtype=np.float32)

    W3 = np.zeros((32, 4), dtype=np.float32)
    b3 = np.zeros((4,), dtype=np.float32)

    pos_scale = 0.2

    for y in range(16):
        y_norm = (y - 7.5) / 7.5
        for x in range(16):
            x_norm = (x - 7.5) / 7.5

            W1[cell_index(0, y, x), 0] = pos_scale * x_norm
            W1[cell_index(2, y, x), 1] = pos_scale * x_norm
            W1[cell_index(2, y, x), 2] = pos_scale * y_norm
            W1[cell_index(2, y, x), 3] = 10.0

            W1[cell_index(2, y, x), 5] = 200.0 * y_norm + 200.0
            W1[cell_index(3, y, x), 5] = -200.0 * y_norm + 200.0

            W1[cell_index(3, y, x), 8] = 10.0
            W1[cell_index(2, y, x), 9] = 200.0 * (y - 11.25)
            W1[cell_index(0, y, x), 10] = 200.0 * (1.25 - x)
            W1[cell_index(0, y, x), 11] = 200.0 * (x - 13.75)

    b1[3] = -5.0
    b1[5] = -395.0
    b1[8] = -5.0
    b1[9] = -5.0
    b1[10] = -5.0
    b1[11] = -5.0

    gate_w = 500.0
    c_gain = 375.0
    dead_zone_far = 12.5
    dead_zone_near = 10.5
    dead_zone_up = 12.5

    # Unit 0: Move_Right_Descending_Far
    W2[3, 0] = gate_w
    W2[5, 0] = gate_w
    W2[8, 0] = gate_w
    W2[9, 0] = -gate_w
    W2[11, 0] = -gate_w
    W2[1, 0] = c_gain
    W2[0, 0] = -c_gain
    b2[0] = -5.0 * gate_w - dead_zone_far

    # Unit 1: Move_Left_Descending_Far
    W2[3, 1] = gate_w
    W2[5, 1] = gate_w
    W2[8, 1] = gate_w
    W2[9, 1] = -gate_w
    W2[10, 1] = -gate_w
    W2[1, 1] = -c_gain
    W2[0, 1] = c_gain
    b2[1] = -5.0 * gate_w - dead_zone_far

    # Unit 2: Move_Right_NoTrail_Fallback
    W2[3, 2] = gate_w
    W2[8, 2] = -gate_w
    W2[11, 2] = -gate_w
    W2[1, 2] = c_gain
    W2[0, 2] = -c_gain
    b2[2] = -3.0 * gate_w - dead_zone_far

    # Unit 3: Move_Left_NoTrail_Fallback
    W2[3, 3] = gate_w
    W2[8, 3] = -gate_w
    W2[10, 3] = -gate_w
    W2[1, 3] = -c_gain
    W2[0, 3] = c_gain
    b2[3] = -3.0 * gate_w - dead_zone_far

    # Unit 4: Upward_Shadow_Right
    W2[3, 4] = gate_w
    W2[5, 4] = -gate_w
    W2[8, 4] = gate_w
    W2[11, 4] = -gate_w
    W2[1, 4] = c_gain
    W2[0, 4] = -c_gain
    b2[4] = -4.0 * gate_w - dead_zone_up

    # Unit 5: Upward_Shadow_Left
    W2[3, 5] = gate_w
    W2[5, 5] = -gate_w
    W2[8, 5] = gate_w
    W2[10, 5] = -gate_w
    W2[1, 5] = -c_gain
    W2[0, 5] = c_gain
    b2[5] = -4.0 * gate_w - dead_zone_up

    # Unit 6: Waiting_For_Launch detector (NOT has_ball)
    W2[3, 6] = -20.0
    b2[6] = 0.0

    # Unit 7: Move_Right_CatchZone
    W2[3, 7] = gate_w
    W2[5, 7] = gate_w
    W2[8, 7] = gate_w
    W2[9, 7] = gate_w
    W2[11, 7] = -gate_w
    W2[1, 7] = c_gain
    W2[0, 7] = -c_gain
    b2[7] = -5.0 * gate_w - dead_zone_near

    # Unit 8: Move_Left_CatchZone
    W2[3, 8] = gate_w
    W2[5, 8] = gate_w
    W2[8, 8] = gate_w
    W2[9, 8] = gate_w
    W2[10, 8] = -gate_w
    W2[1, 8] = -c_gain
    W2[0, 8] = c_gain
    b2[8] = -5.0 * gate_w - dead_zone_near

    b3[0] = 2.0
    W3[6, 1] = 25.0
    b3[1] = 10.0

    W3[0, 2] = 20.0
    W3[2, 2] = 20.0
    W3[4, 2] = 20.0
    W3[7, 2] = 20.0
    b3[2] = 78.0

    W3[1, 3] = 20.0
    W3[3, 3] = 20.0
    W3[5, 3] = 20.0
    W3[8, 3] = 20.0
    b3[3] = 78.0

    return {
        "W1": W1,
        "b1": b1,
        "W2": W2,
        "b2": b2,
        "W3": W3,
        "b3": b3,
    }


def forward_with_activations(obs_flat: np.ndarray, weights: dict):
    x = np.asarray(obs_flat, dtype=np.float32)
    h1 = np.tanh(np.dot(x, weights["W1"]) + weights["b1"])
    h2 = np.tanh(np.dot(h1, weights["W2"]) + weights["b2"])
    logits = np.dot(h2, weights["W3"]) + weights["b3"]
    return logits, h1, h2


def forward(obs_flat: np.ndarray, weights: dict) -> np.ndarray:
    logits, _, _ = forward_with_activations(obs_flat, weights)
    return logits


def act(
    obs_flat: np.ndarray,
    weights: dict,
    deterministic: bool = False,
    rng: np.random.Generator = None,
) -> int:
    logits = forward(obs_flat, weights)
    if deterministic:
        return int(np.argmax(logits))
    shifted = logits - np.max(logits)
    exp_logits = np.exp(shifted)
    probs = exp_logits / np.sum(exp_logits)
    if rng is None:
        return int(np.random.choice(len(probs), p=probs))
    return int(rng.choice(len(probs), p=probs))
