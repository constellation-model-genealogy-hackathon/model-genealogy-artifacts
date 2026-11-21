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
