"""Scalar exercises for grouped policy objectives."""

import math
import statistics


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if isinstance(G, bool) or isinstance(eps, bool):
        raise ValueError("bool not accepted for numeric params")
    if not isinstance(G, int) or G <= 0:
        raise ValueError("G must be positive int")
    if not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps < 0:
        raise ValueError("eps must be finite non-negative number")
    if scale not in ("group", "batch", "none"):
        raise ValueError("scale must be 'group', 'batch', or 'none'")
    if not isinstance(rewards, list):
        raise ValueError("rewards must be a list")
    for r in rewards:
        if isinstance(r, bool):
            raise ValueError("reward must not be bool")
        if not isinstance(r, (int, float)) or not math.isfinite(r):
            raise ValueError("rewards must be finite numbers")
    if len(rewards) == 0:
        return ([], 0.0)
    if len(rewards) % G != 0:
        raise ValueError("len(rewards) must be a multiple of G")

    num_groups = len(rewards) // G

    def sample_std(vals):
        n = len(vals)
        if n <= 1:
            return 0.0
        mean = sum(vals) / n
        variance = sum((v - mean) ** 2 for v in vals) / (n - 1)
        return math.sqrt(variance)

    # Compute batch std for scale=batch
    if scale == "batch":
        batch_std = sample_std(rewards)
        batch_denom = batch_std + eps
    else:
        batch_std = None
        batch_denom = None

    advantages = []
    zero_std_count = 0

    for gi in range(num_groups):
        group = rewards[gi * G: (gi + 1) * G]
        mean_g = sum(group) / G
        std_g = sample_std(group)

        # Count zero-std groups
        if scale in ("group", "none"):
            if std_g <= 1e-8:
                zero_std_count += 1
        else:  # batch
            if batch_std <= 1e-8:
                zero_std_count += 1

        for r in group:
            centered = r - mean_g
            if scale == "group":
                denom = std_g + eps
                adv = centered / denom if denom != 0 else 0.0
            elif scale == "batch":
                adv = centered / batch_denom if batch_denom != 0 else 0.0
            else:  # none
                adv = centered
            advantages.append(adv)

    zero_std_rate = zero_std_count / num_groups
    return (advantages, zero_std_rate)


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    if isinstance(ratio, bool) or isinstance(adv, bool) or isinstance(eps_low, bool):
        raise ValueError("bool not accepted")
    if not isinstance(ratio, (int, float)) or not math.isfinite(ratio) or ratio < 0:
        raise ValueError("ratio must be finite non-negative number")
    if not isinstance(adv, (int, float)) or not math.isfinite(adv):
        raise ValueError("adv must be finite number")
    if not isinstance(eps_low, (int, float)) or not math.isfinite(eps_low) or eps_low < 0:
        raise ValueError("eps_low must be finite non-negative number")

    if eps_high is None:
        eps_high = eps_low
    else:
        if isinstance(eps_high, bool):
            raise ValueError("bool not accepted")
        if not isinstance(eps_high, (int, float)) or not math.isfinite(eps_high) or eps_high < 0:
            raise ValueError("eps_high must be finite non-negative number")

    lo = 1.0 - eps_low
    hi = 1.0 + eps_high
    clipped = max(lo, min(ratio, hi))

    return -min(ratio * adv, clipped * adv)


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    if loss_type not in ("grpo", "dapo"):
        raise ValueError("loss_type must be 'grpo' or 'dapo'")
    if not isinstance(per_token, list) or not isinstance(mask, list):
        raise ValueError("per_token and mask must be lists")
    if len(per_token) != len(mask):
        raise ValueError("per_token and mask must have the same length")

    if not per_token:
        return 0.0

    for i, (tokens, masks) in enumerate(zip(per_token, mask)):
        if not isinstance(tokens, list) or not isinstance(masks, list):
            raise ValueError("Each row must be a list")
        if len(tokens) != len(masks):
            raise ValueError(f"Row {i}: per_token and mask lengths differ")
        for t in tokens:
            if isinstance(t, bool):
                raise ValueError("token loss must not be bool")
            if not isinstance(t, (int, float)) or not math.isfinite(t):
                raise ValueError("token loss must be finite number")
        for m in masks:
            if isinstance(m, bool):
                raise ValueError("mask must not be bool")
            if m not in (0, 1):
                raise ValueError("mask must be 0 or 1")

    if loss_type == "grpo":
        comp_means = []
        for tokens, masks in zip(per_token, mask):
            kept = [t for t, m in zip(tokens, masks) if m == 1]
            if not kept:
                comp_means.append(0.0)
            else:
                comp_means.append(sum(kept) / len(kept))
        return sum(comp_means) / len(comp_means)

    else:  # dapo
        total_loss = 0.0
        total_count = 0
        for tokens, masks in zip(per_token, mask):
            for t, m in zip(tokens, masks):
                if m == 1:
                    total_loss += t
                    total_count += 1
        if total_count == 0:
            return 0.0
        return total_loss / total_count
