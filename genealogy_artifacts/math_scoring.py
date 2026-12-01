"""Extract final answers and grade MATH-500 with Math-Verify."""

import re
from functools import lru_cache

BOX_COMMAND = r"\boxed"
BOX_START = re.compile(r"\\boxed\s*{")
LATEX_GROUP = re.compile(r"\\[\\{}]|[{}]")
INTEGER_ANSWER = re.compile(r"0|-?[1-9][0-9]{0,17}")


def final_box(completion):
    cursor = len(completion)
    while (cursor := completion.rfind(BOX_COMMAND, 0, cursor)) >= 0:
        if match := BOX_START.match(completion, cursor):
            break
    else:
        return None
    start = match.end()
    depth = 1
    for match in LATEX_GROUP.finditer(completion, start):
        if match[0] == "{":
            depth += 1
        elif match[0] == "}":
            depth -= 1
            if depth == 0:
                return completion[start : match.start()]
    return None


def integer_grade(answer, reference):
    if (
        answer is not None
        and INTEGER_ANSWER.fullmatch(answer)
        and INTEGER_ANSWER.fullmatch(reference)
    ):
        # Math-Verify compares two integers exactly, without float tolerance.
        return answer == reference
    return None


@lru_cache(maxsize=1024)
def parse_math_reference(answer):
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse

    return parse(
        "$" + answer + "$",
        extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()],
    )


def grade_math(answer_text, reference, sample_id):
    from math_verify import LatexExtractionConfig, parse, verify

    gold = parse_math_reference(reference)
    if not gold:
        raise ValueError(f"Cannot parse MATH-500 reference for {sample_id}")
    if not answer_text:
        return False, "Missing complete boxed answer"
    answer = parse(
        r"\boxed{" + answer_text + "}",
        extraction_config=[LatexExtractionConfig(boxed_match_priority=0)],
        fallback_mode="no_fallback",
        extraction_mode="first_match",
    )
    return verify(gold, answer), None


FINAL_CUE = re.compile(
    r"(?:^|(?<=[.!?])\s+)(?:\*\*)?(?:(?:therefore|thus|hence|so)[,:]?\s+)?"
    r"(?:####|(?:the\s+)?(?:final\s+)?answer\s*(?:\*\*)?\s*(?:is\b|:))",
    re.I,
)
BARE_NUMBER = re.compile(r"[+-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:\s*/\s*[+-]?\d+)?%?")
QUALIFIER = re.compile(r"\b(?:but|however|instead|wrong|incorrect|rather|or)\b", re.I)


def terminal_expression(value):
    value = value.strip().strip("*`").strip().rstrip(".").strip()
    expression = math_expression(value)
    if BOX_COMMAND not in expression:
        return expression if not QUALIFIER.search(expression) else None
    boxed = final_box(expression)
    if boxed is not None and re.fullmatch(
        r"\\boxed\s*\{" + re.escape(boxed) + r"\}", expression
    ):
        return boxed
    return None


def freeform_math_final(content):
    # Use only the closing expression. An earlier box may contain a tentative result.
    lines = content.strip().splitlines()
    if not lines:
        return None
    if lines[-1].strip() in {r"\]", "$$"} and len(lines) > 1:
        return terminal_expression(lines[-2])
    line = lines[-1].strip().strip("*`").strip().rstrip(".").strip()
    cues = list(FINAL_CUE.finditer(line))
    if cues:
        return terminal_expression(line[cues[-1].end() :])
    if (
        BOX_COMMAND in line
        or BARE_NUMBER.fullmatch(line)
        or (
            line.startswith(("$", r"\(", r"\[", r"\frac"))
            and (line.endswith(("$", r"\)", r"\]")) or line.startswith(r"\frac"))
        )
    ):
        return terminal_expression(line)
    return None


def math_expression(value):
    value = value.strip().rstrip(".").strip(" *`")
    for left, right in (("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")):
        if value.startswith(left) and value.endswith(right):
            return value[len(left) : -len(right)].strip()
    return value


def extracted_math_answer(visible, *, structured=False):
    if structured and len(visible.strip().splitlines()) == 1:
        answer = terminal_expression(visible)
    else:
        answer = freeform_math_final(visible)
    return math_expression(answer) if answer is not None else None


def math_precheck(visible, reference, sample_id, *, structured=False):
    guess = extracted_math_answer(visible, structured=structured)
    if guess is None:
        return "ungradable", None
    try:
        same = integer_grade(guess, reference)
        if same is None:
            same, _ = grade_math(guess, reference, sample_id)
    except ValueError:
        return "ungradable", guess
    return ("math_verified" if same else "verifier_rejection"), guess
