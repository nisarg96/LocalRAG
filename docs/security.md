# Security

## Security model

- Single user, on this machine only. The server binds to loopback.
- Outbound network: model downloads on first start, and web searches you allow (see [Web lookup](web-lookup.md)).
  The web permission is enforced by the server, but it trusts the decision the UI sends with the token.
- Web result snippets are untrusted text. They are passed to the model as data, with the same instruction to
  ignore instructions inside sources as local documents get.
- Every `/api/*` request must carry a per-launch token. The token is generated at startup, passed in the URL
  fragment, and kept in `sessionStorage`. It is removed from the address bar.
- Host headers must be loopback, which blocks DNS-rebinding attacks. No CORS is configured.
- Archive extraction is in memory. Zip-slip paths, absolute paths, encrypted members and tar links are refused.
- Symlinks in folder sources are followed only when they point inside the source root.
- The app refuses to index its own `data/` folder, the project folder, and the filesystem root.
