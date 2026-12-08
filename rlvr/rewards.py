"""Conversational reward callbacks for TRL."""

from rlvr.verifiers import is_truncated, parse_final_line, verify_final_line


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Trả điểm C1 theo thứ tự batch, xem slide 79.

    completions là list completion hội thoại, mỗi phần tử là list một
    message có content kiểu str. Role có thể vắng. answer là list chuỗi
    đáp án C0 và completion_ids là list các list token ID. Ghép ba list
    với độ dài bằng nhau, lệch độ dài gây ValueError. args tùy chọn
    trong kwargs gồm max_len (mặc định 128), eos_token_id (mặc định None)
    và eos_token_ids (list EOS hoặc None). Hợp các EOS đã cung cấp.
    Nếu thiếu mọi EOS, coi như chưa gặp EOS. Dùng cùng miền token và
    giới hạn như is_truncated. Dữ liệu cấu trúc completion/token sai
    gây ValueError. Bỏ qua kwargs dư. Batch rỗng trả [].
    Ví dụ [[{'content': 'Đáp số: 12'}]], ['12'], [[4, 1]] với EOS 1
    và max_len=2 trả [1.0].
    """
    if len(completions) != len(answer) or len(completions) != len(completion_ids):
        raise ValueError("completions, answer, and completion_ids must have the same length")

    if not completions:
        return []

    max_len = kwargs.get("max_len", 128)
    eos_token_id = kwargs.get("eos_token_id", None)
    eos_token_ids = kwargs.get("eos_token_ids", None)

    # Union of EOS token IDs
    eos_set = set()
    if eos_token_id is not None:
        if isinstance(eos_token_id, bool):
            raise ValueError("eos_token_id must not be bool")
        eos_set.add(eos_token_id)
    if eos_token_ids is not None:
        for eid in eos_token_ids:
            if eid is not None:
                if isinstance(eid, bool):
                    raise ValueError("eos token ID must not be bool")
                eos_set.add(eid)

    results = []
    for comp, ans, ids in zip(completions, answer, completion_ids):
        # Validate completion structure
        if not isinstance(comp, list) or len(comp) == 0:
            raise ValueError("Each completion must be a non-empty list")
        msg = comp[0]
        if not isinstance(msg, dict) or "content" not in msg:
            raise ValueError("Each message must be a dict with 'content'")
        if not isinstance(msg["content"], str):
            raise ValueError("content must be str")

        text = msg["content"]

        # Validate token IDs
        if not isinstance(ids, list):
            raise ValueError("completion_ids entry must be a list")

        # Check truncated: len >= max_len and no EOS in ids
        if eos_set:
            # Use is_truncated with any single EOS (but we need to check all)
            # Actually, is_truncated checks for one eos_token_id
            # We need to check: len >= max_len AND no EOS from eos_set in ids
            for tid in ids:
                if isinstance(tid, bool):
                    raise ValueError("token ID must not be bool")
                if not isinstance(tid, int) or tid < 0:
                    raise ValueError("token ID must be non-negative int")
            if not isinstance(max_len, int) or isinstance(max_len, bool) or max_len <= 0:
                raise ValueError("max_len must be positive int")
            truncated = len(ids) >= max_len and not any(tid in eos_set for tid in ids)
        else:
            # No EOS info -> treat as not truncated
            for tid in ids:
                if isinstance(tid, bool):
                    raise ValueError("token ID must not be bool")
                if not isinstance(tid, int) or tid < 0:
                    raise ValueError("token ID must be non-negative int")
            if not isinstance(max_len, int) or isinstance(max_len, bool) or max_len <= 0:
                raise ValueError("max_len must be positive int")
            truncated = False

        score = verify_final_line(text, ans, truncated)
        results.append(score)

    return results


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79.

    Dùng cùng cấu trúc completion và kiểm tra kiểu như correctness_reward.
    Bỏ qua mọi kwargs, gồm answer và metadata cắt. Trả 0.1 (float `0.1`) nếu C1
    parse được và 0.0 trong các ca còn lại, giữ nguyên thứ tự. Batch rỗng trả [].
    Ví dụ content 'Đáp số: -12' được 0.1 dù đáp án thật là 12.
    """
    if not completions:
        return []

    results = []
    for comp in completions:
        if not isinstance(comp, list) or len(comp) == 0:
            raise ValueError("Each completion must be a non-empty list")
        msg = comp[0]
        if not isinstance(msg, dict) or "content" not in msg:
            raise ValueError("Each message must be a dict with 'content'")
        if not isinstance(msg["content"], str):
            raise ValueError("content must be str")

        text = msg["content"]
        value = parse_final_line(text)
        results.append(0.1 if value is not None else 0.0)

    return results


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64.

    Nhận list các list token ID hợp lệ như is_truncated, max_len và cache
    là int với 1 ≤ cache ≤ max_len. Dữ liệu sai gây ValueError. Bỏ qua
    kwargs dư. Tính cả EOS nếu có trong list. Giữ nguyên thứ tự batch.
    Điểm là 0.0 đến và gồm max_len-cache, giảm tuyến tính đến -1.0
    tại max_len, và giữ -1.0 sau đó. List token rỗng nhận 0.0.
    Ví dụ các độ dài 112, 120, 128, 129 cho 0.0, -0.5, -1.0, -1.0.
    """
    if isinstance(max_len, bool) or isinstance(cache, bool):
        raise ValueError("max_len and cache must not be bool")
    if not isinstance(max_len, int) or max_len <= 0:
        raise ValueError("max_len must be positive int")
    if not isinstance(cache, int) or not (1 <= cache <= max_len):
        raise ValueError("cache must be int with 1 <= cache <= max_len")

    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids must be a list")

    start = max_len - cache
    results = []

    for ids in completion_ids:
        if not isinstance(ids, list):
            raise ValueError("Each entry must be a list")
        for tid in ids:
            if isinstance(tid, bool):
                raise ValueError("token ID must not be bool")
            if not isinstance(tid, int) or tid < 0:
                raise ValueError("token ID must be non-negative int")

        L = len(ids)
        if L <= start:
            results.append(0.0)
        elif L >= max_len:
            results.append(-1.0)
        else:
            # Linear interpolation: at start -> 0.0, at max_len -> -1.0
            # L is strictly between start and max_len
            penalty = -(L - start) / cache
            results.append(penalty)

    return results
