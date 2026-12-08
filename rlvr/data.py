"""Split tasks and calibrate offline group sampling."""

import ast
import hashlib
import json


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr must be a str")

    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as e:
        raise ValueError(f"Invalid expression: {e}") from e

    def canonical(node):
        if isinstance(node, ast.Expression):
            return canonical(node.body)
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, int):
                raise ValueError(f"Only integer literals allowed, got {node.value!r}")
            return str(int(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            # dấu trừ một ngôi trước số
            if isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, int):
                return str(-int(node.operand.value))
            raise ValueError("Unary minus only allowed directly before integer literal")
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Add):
                op_str = "+"
            elif isinstance(node.op, ast.Sub):
                op_str = "-"
            elif isinstance(node.op, ast.Mult):
                op_str = "*"
            else:
                raise ValueError(f"Operator not in domain: {type(node.op).__name__}")
            left = canonical(node.left)
            right = canonical(node.right)
            if op_str in ("+", "*"):
                left, right = sorted([left, right])
            return "(" + left + op_str + right + ")"
        raise ValueError(f"Unsupported node type: {type(node).__name__}")

    return canonical(tree)


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    from rlvr.prompting import prompt_hash

    VALID_SPLITS = {"train_pool", "dev", "heldout"}
    SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}

    # Validate and normalize rows
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        for field in ("id", "family", "expr", "prompt", "split"):
            if field not in row:
                raise ValueError(f"Missing field: {field}")
        if not isinstance(row["id"], str) or not row["id"]:
            raise ValueError("id must be non-empty str")
        if not isinstance(row["family"], str) or not row["family"]:
            raise ValueError("family must be non-empty str")
        if not isinstance(row["expr"], str):
            raise ValueError("expr must be str")
        if not isinstance(row["prompt"], list):
            raise ValueError("prompt must be list")
        if row["split"] not in VALID_SPLITS:
            raise ValueError(f"Invalid split: {row['split']}")
        # Non-heldout families must have train_pool or dev
        if row["family"] not in heldout_families and row["split"] == "heldout":
            raise ValueError(f"Family {row['family']} not in heldout_families but has heldout split")

    # Sort rows: by id asc, then by priority (heldout < dev < train_pool), then by JSON repr
    def sort_key(row):
        json_repr = json.dumps(row, ensure_ascii=False, sort_keys=True)
        return (row["id"], SPLIT_PRIORITY.get(row["split"], 99), json_repr)

    sorted_rows = sorted(rows, key=sort_key)

    seen_ids = set()
    seen_prompt_hashes = set()
    seen_fingerprints = set()

    result = {"train_pool": [], "dev": [], "heldout": []}

    for row in sorted_rows:
        rid = row["id"]
        phash = prompt_hash(row["prompt"])
        try:
            fp = expr_fingerprint(row["expr"])
        except (ValueError, TypeError):
            fp = None

        # Check duplicates
        if rid in seen_ids:
            continue
        if phash in seen_prompt_hashes:
            continue
        if fp is not None and fp in seen_fingerprints:
            continue

        # Assign split
        if row["family"] in heldout_families:
            target_split = "heldout"
        else:
            target_split = row["split"]

        seen_ids.add(rid)
        seen_prompt_hashes.add(phash)
        if fp is not None:
            seen_fingerprints.add(fp)

        result[target_split].append(row)

    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    import math
    if isinstance(p, bool) or isinstance(G, bool):
        raise ValueError("bool not accepted")
    if not isinstance(p, (int, float)):
        raise ValueError("p must be a number")
    if not isinstance(G, int):
        raise ValueError("G must be an int")
    if not math.isfinite(p):
        raise ValueError("p must be finite")
    if not (0.0 <= p <= 1.0):
        raise ValueError("p must be in [0, 1]")
    if G < 1:
        raise ValueError("G must be at least 1")

    return p ** G + (1 - p) ** G


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    # Validate parameters
    if isinstance(n, bool) or isinstance(lo, bool) or isinstance(hi, bool):
        raise ValueError("bool not accepted for integer parameters")
    if not isinstance(n, int) or not isinstance(lo, int) or not isinstance(hi, int):
        raise ValueError("n, lo, hi must be int")
    if not isinstance(per_family, bool):
        raise ValueError("per_family must be bool")
    if n < 0:
        raise ValueError("n must be non-negative")
    if not (0 <= lo <= hi <= 8):
        raise ValueError("Need 0 <= lo <= hi <= 8")

    # Validate rows
    seen_ids = set()
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        for field in ("id", "family", "c"):
            if field not in row:
                raise ValueError(f"Missing field: {field}")
        if not isinstance(row["id"], str) or not row["id"]:
            raise ValueError("id must be non-empty str")
        if not isinstance(row["family"], str) or not row["family"]:
            raise ValueError("family must be non-empty str")
        c = row["c"]
        if isinstance(c, bool):
            raise ValueError("c must not be bool")
        if not isinstance(c, int) or not (0 <= c <= 8):
            raise ValueError(f"c must be int in [0, 8], got {c!r}")
        if "n" in row:
            rn = row["n"]
            if isinstance(rn, bool):
                raise ValueError("n field must not be bool")
            if not isinstance(rn, int) or rn != 8:
                raise ValueError(f"n field must be 8, got {rn!r}")
        if row["id"] in seen_ids:
            raise ValueError(f"Duplicate id: {row['id']}")
        seen_ids.add(row["id"])

    if n == 0:
        return []

    # Filter eligible rows
    eligible = [row for row in passrates if lo <= row["c"] <= hi]
    if len(eligible) < n:
        raise ValueError(f"Not enough eligible rows: {len(eligible)} < {n}")

    # Sort by (abs(c-4), id)
    eligible.sort(key=lambda r: (abs(r["c"] - 4), r["id"]))

    if not per_family:
        return [row["id"] for row in eligible[:n]]

    # Round-robin by family
    from collections import defaultdict
    family_queues = defaultdict(list)
    for row in eligible:
        family_queues[row["family"]].append(row["id"])

    # Family names sorted ascending
    family_names = sorted(family_queues.keys())
    # Convert to list of queues in order
    queues = [family_queues[f] for f in family_names]
    # Track position in each queue
    ptrs = [0] * len(queues)

    result = []
    while len(result) < n:
        added_any = False
        for i, fname in enumerate(family_names):
            if len(result) >= n:
                break
            if ptrs[i] < len(queues[i]):
                result.append(queues[i][ptrs[i]])
                ptrs[i] += 1
                added_any = True
        if not added_any:
            break

    return result


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if isinstance(G, bool):
        raise ValueError("G must not be bool")
    if not isinstance(G, int) or G < 1:
        raise ValueError("G must be int >= 1")

    # Validate passrates and build lookup
    seen = set()
    lookup = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        if "id" not in row or "c" not in row:
            raise ValueError("Missing id or c field")
        rid = row["id"]
        c = row["c"]
        if isinstance(c, bool):
            raise ValueError("c must not be bool")
        if not isinstance(c, int) or not (0 <= c <= 8):
            raise ValueError(f"c must be int in [0, 8]")
        if rid in seen:
            raise ValueError(f"Duplicate id in passrates: {rid}")
        seen.add(rid)
        lookup[rid] = c

    # Validate ids
    seen_req = set()
    for rid in ids:
        if rid in seen_req:
            raise ValueError(f"Duplicate id in ids: {rid}")
        seen_req.add(rid)
        if rid not in lookup:
            raise ValueError(f"ID not found in passrates: {rid}")

    if not ids:
        return 0.0

    total = 0.0
    for rid in ids:
        c = lookup[rid]
        p = c / 8.0
        total += zero_std_prob(p, G)

    return total / len(ids)
