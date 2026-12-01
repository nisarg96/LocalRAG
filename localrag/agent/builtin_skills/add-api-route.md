---
name: add-api-route
description: Add a REST route under /api that follows the existing route modules and is protected by the token middleware.
when_to_use: The task asks for a new HTTP endpoint, a new /api route, or a new request and response shape in the web API.
---

# Add an API route

Follow these steps in order. Keep the change small and match the code that already exists.

1. Use `find_symbol` with kind `variable` and name `router` under `localrag/api/` to find the route modules.
   Pick the one closest to the new feature. `localrag/api/routes_chat.py` is a good model for a module with
   pydantic request bodies.
2. Use `read_file` on that module, in line ranges only. Note how it creates `router = APIRouter()`, how each
   handler is decorated, how it reads the settings, and how it imports `AppError` from `localrag.errors`.
3. Use `search_code` with a short query such as "include_router prefix" to find how modules are mounted.
4. Use `read_file` on `localrag/api/app.py` around the `include_router` calls. The mount line for the new
   module must use `prefix="/api"`, like the others.
5. Write the new handler module or add to the closest existing one. Define request bodies as pydantic v2
   models with explicit field types and length limits.
6. Raise `localrag.errors.AppError` for every expected failure, so the error body stays
   `{"error": {"code", "message", "details"}}`. Body validation errors are left to FastAPI and return 422.
7. Register the router in `localrag/api/app.py` with `app.include_router(<module>.router, prefix="/api")`.
   Do not add a new auth check. Every `/api` route already sits behind the token middleware.
8. Add tests in `tests/` with the `client` fixture and the `HEADERS` constant from `tests/conftest.py`.
   Cover the happy path, one validation error, and one error path that uses `AppError`.
9. Add one test that sends the same request without the `X-LocalRAG-Token` header and expects 403 with
   the code `BAD_TOKEN`.
10. Never load a real model in tests. Use `FakeEngine` and `HashEmbedder`, as `tests/conftest.py` does.
11. Run the single new test file first with `python -m pytest -q tests/<file>`. Read the first failure
    before you change anything.
12. When the file passes, run the whole suite with `python -m pytest -q` and confirm nothing else changed.
13. In the final message, list the route path, the method, the request fields, and the test names.
