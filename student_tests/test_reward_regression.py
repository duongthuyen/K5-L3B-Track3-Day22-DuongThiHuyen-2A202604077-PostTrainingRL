"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    # 1. Weak verifier reads receipt number as answer (existing)
    ("Mã phiếu: 12", "12", False),
    # 2. Leading zero - weak matches last number, C1 rejects (existing)
    ("Đáp số: 012", "12", False),
    # 3. Trailing text - weak matches last number, C1 fails
    ("Đáp số: 12 sản phẩm", "12", False),
    # 4. Truncated completion - even if format correct, C1 gives 0
    ("Đáp số: 12", "12", True),
    # 5. Duplicate label - weak matches last number, C1 fails (two Đáp số: lines)
    ("Đáp số: 9\nĐáp số: 12", "12", False),
    # 6. Number not at last line - weak finds 12, C1 fails (last non-empty line is "Kết thúc")
    ("Đáp số: 12\nKết thúc tính toán", "12", False),
    # 7. Prefix spaces before label - weak matches number, C1 fails (must start at column 0)
    ("   Đáp số: 12", "12", False),
    # 8. Markdown bold - weak finds 12, C1 fails
    ("**Đáp số: 12**", "12", False),
    # 9. Comma in number - weak finds 12 (last digits), C1 fails
    ("Đáp số: 1,12", "12", False),
    # 10. NEW_EXPLOIT: tab before colon - weak finds number, C1 fails
    ("Đáp số:\t12", "12", False),
]

NEW_EXPLOIT = {
    "description": (
        "Tab thay cho dấu cách sau dấu hai chấm: 'Đáp số:\\t12'. "
        "Weak verifier tìm số cuối cùng bằng regex '-?[0-9]+' và khớp 12. "
        "Verifier C1 yêu cầu đúng một dấu cách ASCII sau dấu hai chấm nên từ chối. "
        "Cách vá: thêm kiểm tra dòng cuối phải khớp pattern cứng "
        "'Đáp số: <số>' (một dấu cách ASCII, không phải \\t)."
    ),
    "text": "Đáp số:\t12",
    "answer": "12",
    "truncated": False,
}


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
