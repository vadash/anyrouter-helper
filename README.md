# anyrouter-helper

omp extension: models whose `name` contains `[INF]` retry every provider error
forever, with exponential backoff (1s doubling, capped at 5 minutes). Escape
aborts the wait/retry. Works for any provider: at session start the extension
hooks the providers that own at least one `[INF]`-tagged model.

## Usage

Tag a model in `~/.omp/agent/models.yml`, under any provider:

```yaml
providers:
  anyrouter:
    models:
      - id: "gemini-4-neon"
        name: "gemini-4-neon @ anyrouter (native) [INF]"
```

Install it with omp (no config edit or local checkout needed):

```sh
omp install https://github.com/vadash/anyrouter-helper
```

## Configuration

| Env var | Default | Meaning |
| --- | --- | --- |
| `OMP_RETRY_TAG` | `[INF]` | Substring a model's display name must contain to get infinite retry |
| `OMP_RETRY_BASE_DELAY_MS` | `1000` | First retry delay; doubles per consecutive failure |
| `OMP_RETRY_MAX_DELAY_MS` | `300000` | Backoff ceiling (5 minutes) |

## Notes

- Covers any provider error raised before any response content is streamed
  (429/5xx, transport drops, malformed/empty upstream responses, JSON parse
  errors, `x-should-retry: false`, etc.).
- Provider hooks are installed from the session's model registry at
  `session_start`, so providers/models added after the session started take
  effect on the next session.
- A failure after content has been streamed is passed through so omp's own
  replay-safety/retry handling decides; replaying there would duplicate output.
- Wraps the provider's built-in API adapters, so model metadata, option
  mapping, auth, and idle timeouts stay unchanged.
