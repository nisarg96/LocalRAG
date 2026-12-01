---
name: add-loader
description: Add support for a new file type to the ingest pipeline by adding a loader and its extension mapping.
when_to_use: The task asks to index, read or search a new file extension, or to add a new document format to the ingest pipeline.
---

# Add a loader

Loaders take bytes, not paths, and turn them into segments. The pipeline does the chunking.

1. Use `search_code` with the query "LOADERS extension mapping" to find the registry in
   `localrag/ingest/loaders/__init__.py`.
2. Use `read_file` on `localrag/ingest/loaders/__init__.py`, in line ranges only. Read the `LOADERS` dict,
   the `LoadSkip` class, and `load_segments`.
3. Use `read_file` on `localrag/ingest/loaders/text.py`. It is the smallest loader and shows the pattern:
   decode the bytes, raise `LoadSkip` for an empty or unusable file, and return a list of `Segment` values.
4. Decide whether the new format needs a new module or can reuse an existing loader. Prefer reuse. A new
   module goes in `localrag/ingest/loaders/` and follows the same names as its neighbours.
5. Add the extension to the `LOADERS` mapping in `localrag/ingest/loaders/__init__.py`, pointing at the loader
   name. Add a branch to `load_segments` only if the new loader needs one.
6. Respect `ingest.max_file_mb`, which is 50 by default in `localrag/config.py`. Check the size before you
   parse, and raise `LoadSkip` with a clear reason when the file is too large.
7. Raise `LoadSkip` for expected, per-document problems such as binary data, encryption or an empty file.
   Let any other exception propagate. The pipeline records it as a document error and keeps going.
8. Never return `Segment` values with empty text. Keep `line_start` at 1 or greater.
9. Add tests to `tests/test_loaders.py`. Write a tiny fixture file inside the test with `tmp_path`, or as
   bytes in the test body. Assert the segment count, the segment kind, and the text of the first segment.
10. Add one test that a file that is too large raises `LoadSkip`, using a limit passed through the options.
11. Run `python -m pytest -q tests/test_loaders.py` first. Read the first failure before you change code.
12. When it passes, run `python -m pytest -q` for the whole suite.
13. In the final message, list the extension, the loader name, the file changed, and the tests added.
