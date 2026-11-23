# Security policy

Please report security problems **privately**: on GitHub, open the **Security** tab of this project →
**Report a vulnerability**. Do not open a public issue for them.

**Never post an API key, a Cloudflare tunnel token or an operator link** (it contains a token) in an issue, a
discussion, an email or a log you share. If you did: delete the key at OpenAI / Claude / Cloudflare at once and
make a new one.

## How the app is protected
- The operator screens and API listen on this computer only (127.0.0.1), need a per-install token, and check the
  Host header. They are never published through Cloudflare.
- The listener page (phones) runs as a separate service on its own port; it can only receive the translation.
- API keys are kept in the Mac Keychain / a private file on Windows; never in settings, backups, logs or exports.
- Updates are signed with the project's Ed25519 key; the app refuses unsigned, damaged, older or other-edition
  updates, and never updates during a service.

## Supported versions
Only the newest release gets fixes. Update from Settings → About & updates.
