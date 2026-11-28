# Security Policy

## Security Architecture

Hotpath is engineered for self-hosted and VPC-deployed production AI agent fleets:

- **Zero Arbitrary Pickle Execution:** All compiled specialist cartridges store pure tensors in `.pt` files alongside a plain `.meta.json` sidecar and are loaded strictly via `torch.load(..., weights_only=True)`.
- **Cryptographic Cartridge Portability:** Exported `.hotpath.zip` bundles include SHA-256 checksums for both weights and metadata (`manifest.json`), verified in constant time (`hmac.compare_digest`) before loading in an isolated temporary directory (`hotpath verify-bundle <file.hotpath.zip>`).
- **Control-Plane Authentication:** Set `HOTPATH_ADMIN_TOKEN` to require Bearer authentication across all `/api/*` control-plane, playground, shadow audit, export, and trace endpoints.
- **No Open-Relay Billing:** Proxy endpoints (`/v1/chat/completions`, `/v1/messages`) forward the caller's own `Authorization` / `x-api-key` header upstream by default rather than silently billing a server-side key.
- **Browser-Local Privacy:** The Browser Shadow Audit Studio includes a client-side PII detector and 1-click local redactor (`[EMAIL]`, `[PHONE]`, `[SSN]`, `[CARD]`, `[API_KEY]`) that runs entirely inside browser JavaScript before uploading logs.
- **HTTP Hardening:** Emits `X-Content-Type-Options: nosniff`, `X-Frame-Options` (configurable via `HOTPATH_FRAME_OPTIONS`), `Referrer-Policy`, and `Permissions-Policy`, neutralizes CSV formula injection on exports, and supports explicit `HOTPATH_CORS_ORIGINS` allowlists.

## Reporting a Vulnerability

Please report security issues privately to **poudeldarshan44@gmail.com** rather than opening a public issue. We will acknowledge receipt within 48 hours and coordinate a fix before public disclosure.
