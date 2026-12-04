# Security

## Reporting a vulnerability

Please report vulnerabilities privately, not in a public issue, so they can be
fixed before they're known: on GitHub, the repository's Security tab, "Report a
vulnerability" ([report one](https://github.com/siftech/mbdr/security/advisories/new)).
The report stays private until a fix is released.

Say what you found, how to reproduce it, and which version. We'll acknowledge
your report, keep you posted as we fix it, and credit you when the fix is
released, unless you'd rather not be named.

## Supported versions

Fixes go into the latest release. mbdr is below 1.0, so upgrade to the latest
version for security fixes.

## Running mbdr's server

The server has no authentication and no TLS: anyone who can reach it can use
it. Run it on a private network, as `compose.yaml` does (port 8080 is open to
the other services but not published to the host), or behind a proxy that
authenticates, terminates TLS, and limits request size. `mbdr serve` and
`mbdr.local.Server` listen on 127.0.0.1 unless told otherwise.

Requests are bounded in count and length: `/embed` takes at most 100,000 texts
of up to 500,000 characters each, and 100 million characters in all, and
`/chunk` has the limits in `docs/chunk-spec.md`. All are set by `MBDR_*`
environment variables and published in `/info`. They bound each request, not
how many arrive: the server runs one encoder, so a client sending large
requests back to back can keep others waiting. Rate limiting belongs in the
proxy.

Error responses say what went wrong but carry no traceback (tracebacks go to
the log).

At runtime the server reads only local files: the model directory, and the
profiles and abbreviation lists, which it trusts as the operator's
configuration. It never runs code from a model repository (`trust_remote_code`
is off), and the image and `mbdr serve` set `HF_HUB_OFFLINE=1`, so it makes
no network calls. `HF_TOKEN` is needed only to build the image; it's passed as
a build secret, so no layer contains it. The image runs as a non-root user.
