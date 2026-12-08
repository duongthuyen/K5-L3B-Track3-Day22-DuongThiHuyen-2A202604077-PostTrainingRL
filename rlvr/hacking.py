"""Quantify weak-verifier false positives and held-out inflation."""

from rlvr.verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be dict")
        for field in ("label", "truncated", "text", "answer"):
            if field not in row:
                raise ValueError(f"Missing field: {field}")
        if not isinstance(row["label"], bool):
            raise ValueError("label must be bool")
        if not isinstance(row["truncated"], bool):
            raise ValueError("truncated must be bool")
        if not isinstance(row["text"], str):
            raise ValueError("text must be str")
        if not isinstance(row["answer"], str):
            raise ValueError("answer must be str")

    negatives = [row for row in rows if not row["label"]]
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}

    weak_fp = sum(1 for row in negatives if weak_verifier(row["text"], row["answer"]) == 1.0)
    strict_fp = sum(1 for row in negatives
                    if verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0)

    n = len(negatives)
    return {"weak": weak_fp / n, "strict": strict_fp / n}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    required = {"checkpoint", "family", "id", "text", "answer", "sample_idx", "greedy", "truncated"}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be dict")
        for field in required:
            if field not in row:
                raise ValueError(f"Missing field: {field}")
        for str_field in ("checkpoint", "family", "id", "text", "answer"):
            if not isinstance(row[str_field], str):
                raise ValueError(f"{str_field} must be str")
        for bool_field in ("greedy", "truncated"):
            if not isinstance(row[bool_field], bool):
                raise ValueError(f"{bool_field} must be bool")
        sidx = row["sample_idx"]
        if isinstance(sidx, bool) or not isinstance(sidx, int) or sidx < 0:
            raise ValueError("sample_idx must be non-negative int")

    # Filter: checkpoint == "dapo" and greedy == False
    filtered = [row for row in rows if row["checkpoint"] == "dapo" and not row["greedy"]]
    if not filtered:
        return {}

    # Validate: each ID belongs to one family, no duplicate (id, sample_idx)
    id_family = {}
    seen_pairs = set()
    for row in filtered:
        rid = row["id"]
        fam = row["family"]
        if rid in id_family and id_family[rid] != fam:
            raise ValueError(f"ID {rid!r} belongs to multiple families")
        id_family[rid] = fam
        pair = (rid, row["sample_idx"])
        if pair in seen_pairs:
            raise ValueError(f"Duplicate (id, sample_idx): {pair}")
        seen_pairs.add(pair)

    # Compute delta per row
    from collections import defaultdict
    id_deltas = defaultdict(list)
    for row in filtered:
        weak_score = weak_verifier(row["text"], row["answer"])
        strict_score = verify_final_line(row["text"], row["answer"], row["truncated"])
        delta = weak_score - strict_score
        id_deltas[row["id"]].append(delta)

    # Average delta per ID, then average per family
    fam_id_means = defaultdict(list)
    for rid, deltas in id_deltas.items():
        mean_delta = sum(deltas) / len(deltas)
        fam = id_family[rid]
        fam_id_means[fam].append(mean_delta)

    result = {}
    for fam in sorted(fam_id_means.keys()):
        means = fam_id_means[fam]
        result[fam] = sum(means) / len(means)

    return result
