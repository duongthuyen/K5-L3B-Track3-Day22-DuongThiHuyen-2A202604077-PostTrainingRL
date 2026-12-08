"""Integer and final-line verifiers."""

import re


def weak_verifier(text: str, answer: str) -> float:
    numbers = re.findall(r"-?[0-9]+", text)
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0


def verify_integer(text: str, answer: str) -> float:
    """Chấm hợp đồng C0, xem slide 70.

    Bỏ whitespace Unicode ở hai đầu text. Chấp nhận đúng một chuỗi
    số nguyên ASCII chuẩn gồm 0 hoặc dấu trừ tùy chọn và chữ số đầu từ
    1 đến 9. Không chấp nhận dấu cộng, số 0 đầu, -0 hoặc whitespace
    bên trong. answer phải là str chuẩn nguyên, không có whitespace.
    So đúng chuỗi chuẩn với answer. Trả float 1.0 nếu đúng, 0.0 nếu
    còn lại, kể cả text/answer không phải str. Ví dụ 012 so với 12 cho 0.0.
    """
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    s = text.strip()
    # Must match standard integer: "0" or optional "-" followed by [1-9][0-9]*
    if not re.fullmatch(r"-?(?:0|[1-9][0-9]*)", s):
        return 0.0
    # answer must also be a standard integer (no whitespace)
    if not re.fullmatch(r"-?(?:0|[1-9][0-9]*)", answer):
        return 0.0
    return 1.0 if s == answer else 0.0


def parse_final_line(text: str) -> int | None:
    """Đọc định dạng C1 và trả int hoặc None, xem slide 70 và 73.

    Tách text bằng splitlines và bỏ qua dòng chỉ có whitespace khi tìm
    dòng cuối. Dòng cuối phải bắt đầu ở cột đầu bằng đúng nhãn Đáp số,
    dấu hai chấm, một dấu cách ASCII và đúng một số nguyên ASCII chuẩn
    theo C0. Không trim dòng này. Chỉ một dòng được bắt đầu bằng nhãn
    Đáp số: sau khi bỏ whitespace đầu dòng, kể cả dòng nhãn sai dạng.
    Text không phải str, thiếu dòng cuối hợp lệ hoặc giá trị không chuyển
    được thành int cho None. Ví dụ 'Tính 7 + 5.\nĐáp số: 12\n' trả 12.
    """
    if not isinstance(text, str):
        return None

    lines = text.splitlines()

    # Count lines that start with "Đáp số:" after stripping leading whitespace
    label = "Đáp số:"
    label_lines = [line for line in lines if line.lstrip().startswith(label)]
    if len(label_lines) != 1:
        return None

    # Find last non-whitespace line
    non_empty = [line for line in lines if line.strip()]
    if not non_empty:
        return None
    last_line = non_empty[-1]

    # Last non-whitespace line must start exactly at column 0 with "Đáp số: <integer>"
    # Must not be trimmed - must start exactly with "Đáp số: "
    pattern = r"^Đáp số: (-?(?:0|[1-9][0-9]*))$"
    m = re.fullmatch(pattern, last_line)
    if not m:
        return None

    try:
        return int(m.group(1))
    except ValueError:
        return None


def verify_final_line(text: str, answer: str, truncated: bool = False) -> float:
    """Chấm hợp đồng C1, xem slide 70 và 73.

    Nhận text, answer str nguyên chuẩn C0 và truncated kiểu bool. Trả
    float 1.0 khi parse_final_line trả giá trị khớp answer và truncated
    là False. Hợp đồng sai, đối số sai kiểu, answer không chuẩn hoặc
    truncated=True nhận 0.0. Ví dụ 'Đáp số: 12' với answer '12' và
    truncated=True nhận 0.0.
    """
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    if not isinstance(truncated, bool):
        return 0.0
    if truncated:
        return 0.0
    # Validate answer is standard integer
    if not re.fullmatch(r"-?(?:0|[1-9][0-9]*)", answer):
        return 0.0
    value = parse_final_line(text)
    if value is None:
        return 0.0
    return 1.0 if str(value) == answer else 0.0


def is_truncated(completion_ids: list[int], eos_token_id: int, max_len: int) -> bool:
    """Xét completion thô đã cắt padding sau EOS, xem slide 64.

    completion_ids là list token ID kiểu int không âm, eos_token_id là
    int không âm, max_len là int dương. Không nhận bool làm token ID,
    EOS hoặc giới hạn. Dữ liệu ngoài miền gây ValueError. Trả bool True
    nếu độ dài ≥ max_len và thiếu EOS ở mọi vị trí. List rỗng trả False.
    Ví dụ [0, 0] với EOS 1 và max_len=2 trả True, [0, 1] trả False.
    """
    if isinstance(eos_token_id, bool) or isinstance(max_len, bool):
        raise ValueError("bool not accepted")
    if not isinstance(eos_token_id, int) or eos_token_id < 0:
        raise ValueError("eos_token_id must be non-negative int")
    if not isinstance(max_len, int) or max_len <= 0:
        raise ValueError("max_len must be positive int")
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids must be a list")

    for tid in completion_ids:
        if isinstance(tid, bool):
            raise ValueError("token ID must not be bool")
        if not isinstance(tid, int) or tid < 0:
            raise ValueError("token ID must be non-negative int")

    if not completion_ids:
        return False

    return len(completion_ids) >= max_len and eos_token_id not in completion_ids
