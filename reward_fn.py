from sandbox_runner import run_code_with_tests
import textwrap


def make_test_wrapper(mbpp_tests):
    """
    mbpp_tests: a list of small python `assert` lines or a string block. We convert them into a snippet that increments passed/total.
    Example tests: ["assert func(1)==2", "assert func(3)==4"]
    """
    lines = []
    for t in mbpp_tests:
        # sanitize: if line is empty skip
        if not t or not t.strip():
            continue
        # Ensure we don't re-indent leading spaces incorrectly when inserted
        safe = textwrap.indent(f"""
        try:
            {t}
            passed += 1
        except Exception:
            pass
        total += 1
        """, '        ')
        # the indent '        ' matches placement in runner template
        lines.append(safe)
    return ''.join(lines)


def reward_unit_tests(completions, mbpp_tests, timeout=3):
    """
    completions: list[str] code strings
    mbpp_tests: list[str] of assert lines for that example
    returns: list of integer scores (passed tests)
    """
    scores = []
    test_snippet = make_test_wrapper(mbpp_tests)
    for code in completions:
        # Basic postprocessing: if the model returns markdown or triple-backticks, strip it
        if code.strip().startswith('```'):
            # remove code fences
            parts = code.split('```')
            if len(parts) >= 3:
                code = parts[1]
            else:
                code = parts[-1]
        # Ensure the code defines functions at top level (user prompt expects function only)
        passed, total, out, err = run_code_with_tests(code, test_snippet, timeout=timeout)
        scores.append(passed)
    return scores