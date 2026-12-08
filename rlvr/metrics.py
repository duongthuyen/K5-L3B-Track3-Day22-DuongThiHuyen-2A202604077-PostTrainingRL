"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if isinstance(n, bool) or isinstance(c, bool) or isinstance(k, bool):
        raise ValueError("bool not accepted")
    if not isinstance(n, int) or not isinstance(c, int) or not isinstance(k, int):
        raise ValueError("n, c, k must be int")
    if not (1 <= k <= n):
        raise ValueError("Need 1 <= k <= n")
    if not (0 <= c <= n):
        raise ValueError("Need 0 <= c <= n")

    if n - c < k:
        return 1.0

    # 1 - C(n-c, k) / C(n, k)
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if isinstance(iters, bool) or isinstance(seed, bool):
        raise ValueError("bool not accepted for iters/seed")
    if not isinstance(iters, int) or iters <= 0:
        raise ValueError("iters must be positive int")
    if not isinstance(seed, int):
        raise ValueError("seed must be int")

    # Validate keys are same
    if set(a.keys()) != set(b.keys()) or set(a.keys()) != set(families.keys()):
        raise ValueError("a, b, families must have the same set of IDs")
    if not a:
        raise ValueError("Need at least one ID")

    for rid in a:
        if not isinstance(rid, str) or not rid:
            raise ValueError("IDs must be non-empty str")
        va = a[rid]
        vb = b[rid]
        if not isinstance(va, (int, float)) or not math.isfinite(va):
            raise ValueError(f"a[{rid!r}] must be finite number")
        if not isinstance(vb, (int, float)) or not math.isfinite(vb):
            raise ValueError(f"b[{rid!r}] must be finite number")
        fam = families[rid]
        if not isinstance(fam, str) or not fam:
            raise ValueError(f"families[{rid!r}] must be non-empty str")

    # Compute delta for each id
    delta = {rid: a[rid] - b[rid] for rid in a}

    # Group IDs by family, sorted by family name then ID
    from collections import defaultdict
    fam_to_ids = defaultdict(list)
    for rid in sorted(a.keys()):
        fam_to_ids[families[rid]].append(rid)

    # Sort each family's IDs
    sorted_families = sorted(fam_to_ids.keys())
    family_id_lists = [sorted(fam_to_ids[f]) for f in sorted_families]

    # Point estimate: mean of all original deltas
    all_ids = [rid for ids in family_id_lists for rid in ids]
    point_estimate = sum(delta[rid] for rid in all_ids) / len(all_ids)

    # Bootstrap
    rng = random.Random(seed)
    boot_means = []

    for _ in range(iters):
        samples = []
        for ids in family_id_lists:
            m = len(ids)
            for _ in range(m):
                idx = rng.randrange(m)
                samples.append(delta[ids[idx]])
        boot_means.append(sum(samples) / len(samples))

    boot_means.sort()

    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1

    return (point_estimate, boot_means[lo_idx], boot_means[hi_idx])


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not rows:
        return {}

    # Validate k_list
    k_list = list(k_list)
    if len(set(k_list)) != len(k_list):
        raise ValueError("k_list must have unique values")
    for k in k_list:
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError("k_list must contain positive int")

    # Validate rows
    required_fields = {"checkpoint", "family", "id", "sample_idx", "greedy",
                       "formatted", "truncated", "correct", "length"}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be dict")
        for field in required_fields:
            if field not in row:
                raise ValueError(f"Missing field: {field}")
        for str_field in ("checkpoint", "family", "id"):
            if not isinstance(row[str_field], str) or not row[str_field]:
                raise ValueError(f"{str_field} must be non-empty str")
        for bool_field in ("greedy", "formatted", "truncated"):
            if not isinstance(row[bool_field], bool):
                raise ValueError(f"{bool_field} must be bool")
        for int_field in ("sample_idx", "correct", "length"):
            if isinstance(row[int_field], bool):
                raise ValueError(f"{int_field} must not be bool")
            if not isinstance(row[int_field], int):
                raise ValueError(f"{int_field} must be int")
        if row["sample_idx"] < 0:
            raise ValueError("sample_idx must be non-negative")
        if row["correct"] not in (0, 1):
            raise ValueError("correct must be 0 or 1")
        if row["length"] < 0:
            raise ValueError("length must be non-negative")

    # Group by checkpoint
    from collections import defaultdict
    cp_rows = defaultdict(list)
    for row in rows:
        cp_rows[row["checkpoint"]].append(row)

    result = {}

    for cp in sorted(cp_rows.keys()):
        cp_data = cp_rows[cp]

        # Validate: each (cp, id) has consistent family, >= 1 non-greedy, exactly 1 greedy
        # No duplicate sample_idx within (cp, id)
        id_to_family = {}
        id_greedy_rows = defaultdict(list)
        id_normal_rows = defaultdict(list)
        id_sample_idx = defaultdict(set)

        for row in cp_data:
            rid = row["id"]
            fam = row["family"]
            if rid in id_to_family and id_to_family[rid] != fam:
                raise ValueError(f"ID {rid!r} has inconsistent family in checkpoint {cp!r}")
            id_to_family[rid] = fam

            sidx = row["sample_idx"]
            if sidx in id_sample_idx[rid]:
                raise ValueError(f"Duplicate sample_idx {sidx} for id {rid!r}")
            id_sample_idx[rid].add(sidx)

            if row["greedy"]:
                id_greedy_rows[rid].append(row)
            else:
                id_normal_rows[rid].append(row)

        for rid in id_to_family:
            if len(id_greedy_rows[rid]) != 1:
                raise ValueError(f"ID {rid!r} must have exactly one greedy row")
            if len(id_normal_rows[rid]) == 0:
                raise ValueError(f"ID {rid!r} must have at least one non-greedy row")

        # Validate k <= min non-greedy samples
        min_normal = min(len(id_normal_rows[rid]) for rid in id_to_family)
        for k in k_list:
            if k > min_normal:
                raise ValueError(f"k={k} exceeds min non-greedy samples={min_normal}")

        all_ids = sorted(id_to_family.keys())

        def compute_stats(id_subset, all_data_rows):
            """Compute stats for a subset of IDs using rows from all_data_rows."""
            # pass@k per id
            passkvals = {k: [] for k in k_list}
            greedy_corrects = []
            all_formatted = []
            all_truncated = []
            all_lengths = []

            for rid in id_subset:
                normal_rows_for_id = [r for r in all_data_rows if r["id"] == rid and not r["greedy"]]
                greedy_rows_for_id = [r for r in all_data_rows if r["id"] == rid and r["greedy"]]

                n = len(normal_rows_for_id)
                c = sum(r["correct"] for r in normal_rows_for_id)
                for k in k_list:
                    passkvals[k].append(pass_at_k(n, c, k))

                for r in greedy_rows_for_id:
                    greedy_corrects.append(r["correct"])

                for r in normal_rows_for_id + greedy_rows_for_id:
                    all_formatted.append(1 if r["formatted"] else 0)
                    all_truncated.append(1 if r["truncated"] else 0)
                    all_lengths.append(r["length"])

            stats = {}
            for k in k_list:
                stats[f"pass_at_{k}"] = sum(passkvals[k]) / len(passkvals[k])
            stats["greedy_accuracy"] = sum(greedy_corrects) / len(greedy_corrects) if greedy_corrects else 0.0
            stats["format_rate"] = sum(all_formatted) / len(all_formatted) if all_formatted else 0.0
            stats["truncation_rate"] = sum(all_truncated) / len(all_truncated) if all_truncated else 0.0
            stats["mean_length"] = sum(all_lengths) / len(all_lengths) if all_lengths else 0.0
            return stats

        cp_stats = compute_stats(all_ids, cp_data)

        # by_family
        fam_to_ids = defaultdict(list)
        for rid in all_ids:
            fam_to_ids[id_to_family[rid]].append(rid)

        by_family = {}
        for fam in sorted(fam_to_ids.keys()):
            fam_ids = fam_to_ids[fam]
            by_family[fam] = compute_stats(fam_ids, cp_data)

        cp_stats["by_family"] = by_family
        result[cp] = cp_stats

    return result
