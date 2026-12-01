---
name: fix-failing-test
description: Diagnose one failing test, decide whether the test or the code is wrong, and make the smallest fix.
when_to_use: A test fails, the task says a test is red, or a change broke an existing test.
---

# Fix a failing test

Do not guess. Read the first failure, then decide which side is wrong.

1. Run `run_command` with the argv `["python", "-m", "pytest", "-q", "-x", "<path>"]`, where `<path>` is the
   failing test file or test id. The `-x` flag stops at the first failure.
2. Read the first failure only. Note the file, the line, the expected value and the actual value.
3. Use `read_file` on the failing lines of the test. Keep the range small, around 40 lines.
4. Use `find_symbol` to find the function the test calls, then `read_file` on its definition.
5. Decide which side is wrong. Write one sentence that says why. The test is wrong when it asserts behaviour
   the task did not ask for, or when it uses a stale name or fixture. The code is wrong when it breaks a
   behaviour the test correctly describes.
6. Make the smallest change that fixes the wrong side. Use `propose_edit` with search and replace blocks
   copied exactly from the `read_file` output, without the line-number prefixes.
7. Do not weaken an assertion to make the test pass unless the assertion itself is wrong, and say so.
8. Do not change unrelated code, formatting or imports in the same edit.
9. Rerun the same command from step 1 and confirm the failure is gone.
10. Run the whole test file without `-x` to catch any second failure in the same file.
11. If the same test fails again after one fix, stop. Report the new failure and what you tried. Do not make a
    third guess.
12. Run `python -m pytest -q` on the whole suite before you finish, when the change touched shared code.
13. In the final message, state which side was wrong, the reason, the file changed, and the final test result.
