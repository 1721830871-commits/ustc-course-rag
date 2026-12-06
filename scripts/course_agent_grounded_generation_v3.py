"""Select supporting passages for each part of a question with one grounded Qwen call."""

import atexit
import hashlib
import json
import math
import re
import subprocess
import sys
from difflib import SequenceMatcher
from pathlib import Path
from threading import Lock

from course_agent_generation_v1 import (
    MAX_TOKENS,
    MODEL,
    identity as base_identity,
    runtime,
)
from course_agent_grounded_generation_v2 import (
    MAX_ANSWERS,
    directly_measures,
    evidence_units,
    question_words,
)

SYSTEM = """你是历史点评问答助手。仅根据给定原文逐项答题。无法从原文得出的答案写“未提及”。只写各项答案，尽量直接使用原话。"""

_process = None
_lock = Lock()
_punctuation = re.compile(r"[？?！!。；;，,：:]|、(?=多少|几|哪|什么|如何|是否)")
_demand = re.compile(
    r"怎么|怎样|如何|是否|有没有|有无|能否|[哪几]|什么|为何|为啥|多少|多大|多长|多久|吗|么|举.{0,4}例|举一个|说一个|给我|说清|写明|报出|列出|告诉我|包括|分别|谁"
)
_scope = re.compile(r"《[^》]+》")
_number = r"(?:\d+(?:\.\d+)?|[一二两三四五六七八九十百千万零半]+)"
_unit_patterns = (
    (
        r"尺寸|长宽|直径|边长|多宽|多高",
        r"(?:[aAbB][0-9]\b|\d\s*[×xX*:]\s*\d|"
        + _number
        + r"\s*(?:[毫厘分千]?米|寸|英尺|cm|mm|inch))",
    ),
    (
        r"(?:几|多少)(?:个)?(?:天|日|周|小时|分钟|秒钟)|多(?:久|长时间)|时长",
        _number + r"\s*(?:个|来|多)?(?:天|日|周|月|年|小时|分钟|分[钟鐘]|秒|刻钟)",
    ),
    (r"(?:多少|几)(?:个)?(?:人|位)", _number + r"\s*(?:个|多|来|余)?(?:人|位|名)"),
    (r"(?:多少|几)(?:个)?字|字数", _number + r"\s*(?:个)?字|\d\s*[wWkK万千]"),
    (r"(?:几|多少)(?:个)?(?:道|题)", _number + r"\s*(?:道|题)"),
    (
        r"(?:几|多少)(?:份|篇|组|套|场|首|门|件|页)",
        _number + r"\s*(?:份|篇|组|套|场|首|门|件|页)",
    ),
    (r"(?:多少|几)(?:元|块钱)|多少钱", _number + r"\s*(?:元|块|圆)|[￥¥]\s*\d|免费"),
)
_meta_term = re.compile(r"(?:学期|选的|修读)")
MAX_SHOWN_UNITS = 8


def identity():
    return {
        **base_identity(),
        "algorithm": "requirement_evidence_alignment_v3",
        "system_sha256": hashlib.sha256(SYSTEM.encode()).hexdigest(),
        "max_model_calls": 1,
        "max_answers": MAX_ANSWERS,
        "max_shown_units": MAX_SHOWN_UNITS,
        "adapters": [],
    }


def requirements(question):
    """Keep the student's own wording for each demand, omitting scope and introductory clauses."""
    phrases = []
    for clause in _punctuation.split(question):
        split = re.split(r"以及|并且|另外|同时(?:也)?", clause)
        pieces = (
            split
            if len(split) > 1 and all(_demand.search(p) for p in split)
            else [clause]
        )
        phrases.extend(p.strip() for p in pieces if p.strip())
    wanted = [p for p in phrases if _demand.search(_scope.sub("", p))]
    if not wanted:
        wanted = [phrases[-1] if phrases else question]
    parts = []
    for phrase in wanted:
        title = _scope.search(phrase)
        if title:
            tail = phrase[title.end() :].lstrip("的 ，,")
            if tail and _demand.search(tail):
                phrase = tail
        if (
            parts
            and _meta_term.search(phrase)
            and re.search(
                r"哪[一个]*学期|写明.{0,5}学期|标明.{0,5}学期|写清.{0,5}学期", phrase
            )
        ):
            continue
        if parts and re.fullmatch(
            r"(?:请)?(?:举|给)(?:我)?[一个种条项]+(?:具体|亲身|实际)?(?:例子|实例|例|即可|就好)",
            phrase,
        ):
            continue
        if parts and re.fullmatch(r"(?:这|两|[三四五])项分别(?:是)?多少", phrase):
            continue
        # Paired quantity nouns can share a predicate ("A次数和B次数分别是多少").
        pair = re.search(
            r"([\u3400-\u9fffA-Za-z]{1,14}?)(次数|人数|字数|时长|数量|费用|时间|长度)(?:和|与|及|、)([\u3400-\u9fffA-Za-z]{1,12}?)(?:\2)",
            phrase,
        )
        if pair:
            first = re.split(r"把|将|包括|写出|想知道|请问|分别", pair[1])[-1]
            parts.extend([first + pair[2], pair[3] + pair[2]])
            continue
        if phrase not in parts:
            parts.append(phrase)
    # "想知道同学怎么准备。给我一种本人做过的做法" describes one request.
    if (
        len(parts) > 1
        and parts[0].startswith(("想知道", "我想知道"))
        and parts[1].startswith(("给我", "举一", "说一"))
    ):
        parts.pop(0)
    return parts


def nomination_scores(question, parts, units):
    counts = {}
    lowered = [u["text"].casefold() for u in units]
    for part in parts:
        for w in sorted(question_words(part)):
            counts[w] = sum(w in line for line in lowered)
    personal = bool(
        re.search(
            r"亲自|亲身|自己.{0,6}(?:做|写|用|唱|练)|学生.{0,8}(?:确实|实际)", question
        )
    )
    scores = []
    for part in parts:
        words = sorted(question_words(part))
        values = []
        for line in lowered:
            value = sum(
                (len(w) - 1) * math.log1p(len(units) / (counts[w] + 1))
                for w in words
                if w in line
            )
            if personal and re.search(
                r"本人|我(?:的|们|用|做|写|选|练|唱|录|交)|自己.{0,4}(?:写|做)|(?:写|做|选|用|练|交|试|准备|尝试|完成)了",
                line,
            ):
                value += 3
            if any(
                re.search(demand, part) and re.search(shape, line, re.I)
                for demand, shape in _unit_patterns
            ):
                value += 5
            values.append(value)
        scores.append(values)
    return scores


def nominate(question, parts, units):
    """Reserve places for each subquestion; boost passages that support multiple parts."""
    scores = nomination_scores(question, parts, units)
    normalized = [[v / (max(row) or 1) for v in row] for row in scores]
    combined = [sum(col) for col in zip(*normalized)]
    order = sorted(range(len(units)), key=lambda j: (-combined[j], j))
    selected = set(order[:2])
    for row in scores:
        selected.update(
            sorted(range(len(units)), key=lambda j: (-row[j], -combined[j], j))[:2]
        )
    for j in order:
        if len(selected) >= MAX_SHOWN_UNITS:
            break
        selected.add(j)
    chosen = [j for j in order if j in selected][:MAX_SHOWN_UNITS]
    # Named algorithms or other literal identifiers can bind a first-person
    # example to one reviewer. Retain that writer's neighboring evidence.
    names = re.findall(
        r"(?<![A-Za-z])[A-Z][A-Z0-9-]{1,}(?![A-Za-z])", _scope.sub("", question)
    )
    if names and re.search(r"这个人|那个人|[他她]的|同学写|那位", question):
        authors = {u["review_id"] for u in units if any(n in u["text"] for n in names)}
        if len(authors) == 1:
            chosen = [j for j in order if units[j]["review_id"] in authors][
                :MAX_SHOWN_UNITS
            ]
    return [{**units[j], "id": i} for i, j in enumerate(chosen, 1)]


def allows_value(ask, text):
    if not directly_measures(ask, text):
        return False
    for demand, shape in _unit_patterns:
        if re.search(demand, ask) and not re.search(shape, text, re.I):
            if not re.search(r"没有.{0,4}(?:限制|要求)|不限|无限制|不作要求", text):
                return False
    return True


def source_window(text, left, right):
    # For a short sentence keep the subject, exceptions, coordinated answers
    # and negation together. Longer unpunctuated reviews need clause boundaries.
    if len(text) <= 85:
        return text
    delim = re.compile(r"[，,；;。！？!?]|(?<=[）)])\s+|\s+(?=[\u3400-\u9fff])")
    bounds = [0, *(m.end() for m in delim.finditer(text)), len(text)]
    begin = max(pos for pos in bounds if pos <= left)
    end = min(pos for pos in bounds if pos >= right)
    return text[begin:end].strip() or text[left:right]


def parse_rows(raw, parts):
    """Discard copied questions and preserve a model abstention for each numbered item."""
    clean = raw.replace("**", "").strip()
    leading = re.compile(
        r"(?m)^\s*(?:[-•]\s*)?(?:问题|子问)?\s*[（(]?(\d+)[)）.、：:]\s*"
    )
    starts = list(leading.finditer(clean))
    if not starts:
        if len(parts) == 1 and clean:
            return {1: clean}
        raise ValueError("Missing numbered answers")
    rows = {}
    for i, match in enumerate(starts):
        n = int(match[1])
        if not 1 <= n <= len(parts):
            continue
        end = starts[i + 1].start() if i + 1 < len(starts) else len(clean)
        row = clean[match.end() : end].strip()
        row = row.replace(parts[n - 1] + "？", "").replace(parts[n - 1] + "?", "")
        row = re.sub(r"^(?:答|答案|回答)\s*[：:]\s*", "", row.strip())
        rows[n] = row.strip()
    return rows


def normalized(text):
    chars, offsets = [], []
    for i, char in enumerate(text):
        if char.isalnum():
            chars.append(char.casefold())
            offsets.append(i)
    return chars, offsets


def locate_answer(answer, part, shown, question=""):
    """Trace the answer-bearing words to a passage. Model prose never becomes a claim."""
    if not answer or re.search(
        r"(?:未|没有|没)(?:曾|明确|具体)?(?:提及|说明|指出|提供|提到|交代|给出)|无法(?:确认|确定|得知|判断|回答)|不清楚|不知道",
        answer,
    ):
        return None
    # Ignore the model's echoed question if it paraphrased the numbered row.
    if re.search(r"[？?]\s*(?:答|答案|回答)\s*[：:]", answer):
        answer = re.split(r"[？?]\s*(?:答|答案|回答)\s*[：:]", answer)[-1]
    titles = [
        name
        for name in re.findall(r"《([^》]{1,80})》", answer)
        if name not in question
    ]
    tokens, _ = normalized(answer)
    question_key = "".join(normalized(part)[0])
    if not tokens or "".join(tokens) in question_key:
        return None
    best, best_value = None, 0
    for unit in shown:
        if titles and not any(name in unit["text"] for name in titles):
            continue
        source, indices = normalized(unit["text"])
        blocks = SequenceMatcher(
            None, tokens, source, autojunk=False
        ).get_matching_blocks()
        anchors = []
        score = 0
        for a, b, size in blocks:
            fragment = "".join(tokens[a : a + size])
            if size < 2 or fragment in question_key:
                continue
            score += min(size, 12) ** 2
            anchors.append((size, b, b + size - 1))
        if not anchors:
            continue
        longest, left, right = max(anchors, key=lambda hit: hit[0])
        if longest < 3 and len(anchors) == 1:
            fragment = "".join(source[left : right + 1])
            novel = (
                set(tokens)
                - set(normalized(part)[0])
                - set("答是的在为通过方式以用可以了有")
            )
            if not novel or not novel <= set(fragment):
                continue
        detail = source_window(unit["text"], indices[left], indices[right] + 1)
        if not allows_value(part, detail):
            continue
        if score > best_value:
            best_value = score
            best = unit, detail
    return best


def polar_answer_visible(part, detail):
    # The same displayed answer may already state the result of another yes/no question.
    match = re.fullmatch(r"(.{2,16}?)(?:是|为)(.{2,10}?)的?[吗么]", part)
    if not match or match[1] not in detail:
        return False
    predicate = match[2]
    subject = re.escape(match[1])
    if re.search(subject + r"[^，。；,;]{0,8}" + re.escape(predicate), detail):
        return True
    opposites = {"开": "闭", "闭": "开", "有": "无", "无": "有", "单": "双", "双": "单"}
    return (
        len(predicate) >= 2
        and predicate[0] in opposites
        and bool(
            re.search(
                subject
                + r"[^，。；,;]{0,8}"
                + re.escape(opposites[predicate[0]] + predicate[1:]),
                detail,
            )
        )
    )


def materialize(raw, parts, shown, question=""):
    rows = parse_rows(raw, parts)
    claims, covered, details = {}, set(), []
    for index, part in enumerate(parts, 1):
        found = locate_answer(rows.get(index, ""), part, shown, question)
        if not found:
            continue
        unit, detail = found
        key = (unit["review_id"], unit["start"], detail)
        if key not in claims:
            if len(claims) == MAX_ANSWERS:
                continue
            term = unit["term"]
            prefix = f"{term}的点评记载" if term else "一条历史点评记载"
            cite = dict(
                review_id=unit["review_id"],
                term=term,
                start=unit["start"],
                end=unit["end"],
                quote=unit["text"],
                sentence_id=unit["id"],
            )
            claims[key] = dict(text=f"{prefix}，“{detail}”", citations=[cite])
            details.append(detail)
        covered.add(index)
    missing = [
        part
        for i, part in enumerate(parts, 1)
        if i not in covered and not any(polar_answer_visible(part, d) for d in details)
    ]
    return dict(
        action="answer" if claims else "insufficient",
        claims=list(claims.values()),
        missing_requirements=missing,
    )


def run_worker():
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    model_dir, _ = runtime()
    model, tok = load(str(model_dir))
    sampler = make_sampler(temp=0.0)

    def run(question, parts, units):
        if len(units) == 1:
            src = units[0]["text"]
        else:
            src = "\n".join(
                f"〔{u['term'] or '学期未标'}点评〕{u['text']}" for u in units
            )
        ask = "\n".join(f"{i + 1}. {part}？" for i, part in enumerate(parts))
        content = f"请阅读原文：“{src}”\n并回答：\n{ask}\n逐题简答。"
        # Preserve qualifiers that are external to a numbered demand, such
        # as requiring a personal example or a single term for several values.
        if len(units) > 1 and re.search(
            r"亲身|亲自|确实|任选|同一|各自|分别举|只用|仅限", question
        ):
            content = f"学生原问：{question}\n点评是供引用的资料。\n" + content
        prompt = tok.apply_chat_template(
            [dict(role="system", content=SYSTEM), dict(role="user", content=content)],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if not prompt.rstrip().endswith("</think>"):
            prompt += "<think>\n\n</think>\n\n"
        encoded = tok.encode(prompt, add_special_tokens=False)
        chunks = []
        last = None
        for last in stream_generate(
            model, tok, prompt=encoded, max_tokens=MAX_TOKENS, sampler=sampler
        ):
            chunks.append(last.text)
        raw = "".join(chunks)
        if "</think>" in raw:
            raw = raw.rsplit("</think>", 1)[-1].strip()
        elif "<think>" in raw:
            raw = ""
        return dict(
            raw=raw,
            usage=dict(
                input_tokens=len(encoded),
                output_tokens=last.generation_tokens if last else 0,
            ),
        )

    run(
        "怎么考核？",
        ["怎么考核"],
        [dict(id=1, review_id=1, term="", text="这门课采用闭卷考试。")],
    )
    mx.synchronize()
    print(json.dumps(dict(ready=True)), flush=True)
    for line in sys.stdin:
        try:
            response = run(**json.loads(line))
        except Exception as err:
            response = dict(error_type=type(err).__name__, usage={})
        print(json.dumps(response, ensure_ascii=False), flush=True)


def close():
    global _process
    if _process is not None and _process.poll() is None:
        _process.stdin.close()
        try:
            _process.wait(timeout=6)
        except subprocess.TimeoutExpired:
            _process.terminate()
            _process.wait()
    _process = None


def prepare():
    global _process
    if _process is None or _process.poll() is not None:
        _, executable = runtime()
        _process = subprocess.Popen(
            [executable, str(Path(__file__).resolve()), "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        atexit.register(close)
        line = _process.stdout.readline()
        if not line or not json.loads(line).get("ready"):
            close()
            raise RuntimeError("Local grounded generator failed to initialize")
    return identity()


def generate(question, evidence):
    parts = requirements(question)
    units = evidence_units(evidence)
    if not units:
        return dict(
            action="insufficient",
            claims=[],
            missing_requirements=parts,
            model=MODEL,
            model_calls=0,
            usage=dict(input_tokens=0, output_tokens=0),
        )
    shown = nominate(question, parts, units)
    with _lock:
        prepare()
        req = dict(
            question=question,
            parts=parts,
            units=[
                {k: u[k] for k in ("id", "term", "review_id", "text")} for u in shown
            ],
        )
        _process.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        _process.stdin.flush()
        line = _process.stdout.readline()
        if not line:
            close()
            raise RuntimeError("Local grounded generator exited before replying")
        reply = json.loads(line)
    if "error_type" in reply:
        result = dict(
            action="generation_error", claims=[], error_type=reply["error_type"]
        )
    else:
        try:
            result = materialize(reply["raw"], parts, shown, question)
        except (ValueError, TypeError, KeyError):
            result = dict(
                action="generation_error", claims=[], error_type="invalid_model_output"
            )
    return {
        **result,
        "raw": reply.get("raw", ""),
        "model": MODEL,
        "model_calls": 1,
        "source_units": len(units),
        "shown_units": len(shown),
        "requirements": parts,
        "usage": reply["usage"],
    }


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    run_worker()
