# Deploy remote MCP over TLS on a controlled LAN or VPN

This observer deployment gives one non-root camera process ownership of sensor 0.
A dedicated Caddy instance terminates HTTPS on the VPN interface and forwards
two paths to Uvicorn over a Unix socket. The backend checks the original Host,
any Origin and each bearer. Uvicorn ignores forwarded headers. The backend opens
the camera during ASGI startup and drains it at shutdown. Use one worker.

## Provision the target

1. Reserve a dedicated VPN address and DNS name, for example
   `camera.example` at `10.8.0.10`. Issue a certificate with that DNS SAN and
   distribute the CA to clients. Permit inbound TCP 443 only on the chosen
   interface from approved VPN peers. Apply a per-peer connection limit at
   the VPN gateway. Deny other inbound MCP traffic. Allow backend egress only
   to the approved HTTPS introspection service and required DNS. Account for
   address changes in the firewall. The proxy uses a provisioned certificate.
2. Select the deployment issuer and register a confidential introspection
   client plus a separate test client supporting authorization code with PKCE.
   Production issuer selection and registration are pending. The example uses
   issuer `https://id.example`, authorization server metadata at
   `https://id.example/.well-known/oauth-authorization-server`, and audience
   `https://camera.example/mcp`. Confirm the issuer's advertised endpoints,
   RFC 8707 resource support, Basic introspection authentication and response
   claims with its administrator. Provision the issuer CA for the backend's
   HTTPS client and verify its trust chain. [OAuth contract](adr/ADR-mcp-remote-oauth.md)
3. On Jetson install the checkout at `/opt/imx-camera-toolkit` and use the
   JetPack Python with system site packages. Run the following in the checkout
   before starting either unit.

   ```bash
   uv venv --python /usr/bin/python3 --system-site-packages --allow-existing .venv
   uv sync --frozen --extra mcp --extra preview --no-dev
   .venv/bin/uvicorn --version
   /usr/bin/caddy version
   ```

4. Install Caddy with its standard HTTP modules at the unit's binary path.
   Provision distinct system users `imx-mcp` and `imx-mcp-proxy`, with the
   private group `mcp-proxy` limited to those accounts. Give the camera user
   access to Argus and the required video devices. Keep the checkout and units
   administrator-owned. Reserve sensor 0 for this process. If preview already
   owns that sensor, a combined application must supply its existing camera
   to the remote host. Schedule the standalone trial with exclusive ownership.
5. Under `/etc/imx-mcp` install the [Caddyfile](../deploy/mcp/Caddyfile) and a
   root-owned `resource.env` with these non-secret settings. Replace sample
   addresses, issuer metadata and paths with the actual deployment values.

   ```ini
   MCP_AUTHORITY=camera.example
   MCP_BIND=10.8.0.10
   MCP_TLS_PORT=443
   MCP_SOCKET=/run/imx-mcp/backend.sock
   MCP_ORIGIN=https://observer.example
   MCP_CERT=/etc/imx-mcp/tls/fullchain.pem
   MCP_KEY=/etc/imx-mcp/tls/privkey.pem
   MCP_ISSUER=https://id.example
   MCP_INTROSPECTION=https://id.example/oauth2/introspect
   MCP_CLIENT_ID=camera-resource
   ```

   For a non-default port include it in the authority and registered audience.
   Provision the private key readable only by the administrator and proxy
   account. Place the introspection secret in root-owned mode-0600
   `/etc/imx-mcp/introspection-secret`. systemd supplies it through
   `LoadCredential`. The service accounts need directory traversal to their
   respective files. Keep tokens out of command arguments, URLs and logs.

6. Install the [backend unit](../deploy/mcp/imx-mcp.service) and
   [proxy unit](../deploy/mcp/imx-mcp-proxy.service) under
   `/etc/systemd/system`. Run as the target administrator:

   ```bash
   systemd-analyze verify /etc/systemd/system/imx-mcp*.service
   systemctl daemon-reload
   systemctl start imx-mcp.service imx-mcp-proxy.service
   systemctl is-active imx-mcp.service imx-mcp-proxy.service
   ss -lx | grep /run/imx-mcp/backend.sock
   ss -ltn
   ```

   Confirm the parent socket directory is mode 0750 and an unrelated local
   user cannot traverse it. From a second machine confirm only the VPN proxy
   address accepts connections. Check the service memory, process and file
   descriptor limits against the target workload. Caddy limits header size and
   read/write time, streams POST bodies and sets a five-second upstream header
   deadline around the backend's four-second request budget.

## Verify from a second machine

Use the approved client to discover the resource via
`https://camera.example/.well-known/oauth-protected-resource/mcp`, complete
PKCE login and obtain two short-lived bearers for the exact resource. Grant
one `mcp:camera:status` and give the second a valid identity without that grant.
Save them in separate mode-0600 files in a private runtime directory. Run in
the client checkout using Python 3.10 or later:

```bash
python3 deploy/mcp/verify.py --resource https://camera.example/mcp \
  --issuer https://id.example --origin https://observer.example \
  --ca /path/to/lan-ca.pem --observer-token /private/path/observer \
  --unscoped-token /private/path/unscoped
```

The probe verifies TLS hostname and CA, public discovery, preflight, exact
Host and Origin, query rejection, missing and invalid credentials, insufficient
scope, slow upload, disconnect and a successful scoped JSON-RPC call. Remove
the credential files after the run. Use the real client to confirm a revoked
bearer receives HTTP 401. The probe expects a valid observer for its slow
upload and final status call. Repeat the probe with fresh credentials after
issuer rotation. Record each attempt in the
[validation report](mcp/remote-validation-report.md). For introspection secret rotation,
provision the replacement, atomically replace the root-owned file, restart the
backend, verify a scoped call, then retire the previous secret. For certificate
renewal install the new chain and matching key together, restart the dedicated
proxy and verify from a client with the deployment trust store.

Caddy access logging is off and its runtime logger discards messages in this
dedicated instance. Uvicorn access logging is off. Restrict journal access and
configure retention and expiry for the backend's JSON audit events. Inspect
proxy, backend, gateway and collector logs using synthetic canaries before
enabling production traffic. [Audit and retention](mcp/remote-audit.md)

## Opening the production preview

Open the operator-provided HTTPS preview root (`/`) in the system browser.
A fresh browser session shows the field-mode login page. Enter a preview
service token with `stream:read` there. The page exchanges it at
`POST /auth/session` for a session-only HttpOnly cookie. A browser with a
valid preview session can reuse it on that origin. The preview service checks
the session for WebRTC signaling and HLS playlists and segments. Keep the
preview token in the viewer login flow and the MCP access token in the MCP
client. [Preview URL discovery decision](adr/ADR-mcp-threat-model-and-access-policy.md#preview-url-discovery-decision)

Keep the existing preview hostname, TLS routing, field-mode login and session
cookies on the preview service. Verify unauthenticated media denial, authorized
login, first decoded frame and continued playback during the MCP trial on a
shared-camera deployment, or before and after the exclusive trial on a
single-sensor installation. [Browser deployment](GPU_CAMERA_YOLO_GUIDE.md)

## Evidence and release gate

The workstation trial used macOS 27.2.1, CPython 3.11.13, Caddy 2.11.9,
Uvicorn 0.52.0, MCP SDK 2.3.0, a local certificate for localhost, loopback TCP
18443 and a Unix upstream socket. The standard-library probe passed with real
TLS and Streamable HTTP, a mock camera and synthetic issuer introspection.

Target sign-off requires a second operator to record the date, revision,
client and proxy versions, gateway/firewall policy, issuer and discovery URLs,
certificate verification, probe results, rotation, log inspection and browser
playback. Record the Jetson model, sensor, JetPack/L4T, camera mode, FPS and
power mode. Target issuer, gateway and physical Jetson verification are pending.
