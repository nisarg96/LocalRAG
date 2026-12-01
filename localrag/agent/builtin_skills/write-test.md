---
name: write-test
description: Write focused pytest tests that use the shared fixtures and never load a real model.
when_to_use: The task asks for a new test, more test coverage, or a regression test for a behaviour.
---

# Write a test

Keep each test small and offline. The suite must finish inside its time limit.

1. Use `list_dir` on `tests/` to see the existing test files. Pick the file that matches the module under test.
   If none fits, create a new file in `tests/` whose name starts with `test_` and names the topic.
2. Use `read_file` on `tests/conftest.py`. Note the fixtures `settings`, `client` and the `HEADERS` constant.
   Note that `async def` tests run through a hook in this file. There is no pytest-asyncio.
3. Use `grep` with a pattern such as `^def test_` on the chosen test file. Match the naming style and the
   helper functions already in the file.
4. Use `find_symbol` to locate the code under test. Then `read_file` only the lines you need.
5. Write one behaviour per test. Give the test a name that states the behaviour, such as
   `test_<thing>_<expected result>`.
6. Use the `settings` fixture for any test that touches the database or the data folder. Do not write into
   the real `data/` folder.
7. Never load a real model. Use `FakeEngine` and `HashEmbedder`, which `tests/conftest.py` already uses. For an
   agent backend, use a scripted backend whose `complete` returns canned replies in order.
8. For an HTTP test, use the `client` fixture and pass `headers=HEADERS`. Check the status code first and
   then the JSON body.
9. Use `tmp_path` for any file the test writes. Use `monkeypatch` to change environment variables or settings.
10. Use `pytest.mark.parametrize` when several inputs check the same behaviour.
11. Keep each sleep to 0.05 seconds or less. If the test must wait for something, poll with a deadline of
    5 seconds.
12. Run the single file first with `python -m pytest -q tests/<file>`. If it fails, read the first failure
    and fix the test or the code, and say which one was wrong and why.
13. Run `python -m pytest -q` for the whole suite before you finish.
14. In the final message, list each new test name and what it checks.
