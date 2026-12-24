# anyrouter-helper

omp extension: active main and subagent conversation turns whose model `name`
contains `[INF]` retry provider errors forever before response content starts.
The backoff ceiling starts at 1s, doubles, and caps at 5 minutes. Each wait is
randomized between half that ceiling and the ceiling. Escape aborts the wait/retry.
Compaction, side requests, probes, idle sessions, and unrecognized routing IDs
retain normal provider retries, with a finite request deadline instead of
receiving infinite retries. Untagged models are unchanged.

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

## Update

```sh
omp plugin upgrade anyrouter-helper
```

## Configuration

| Env var | Default | Meaning |
| --- | --- | --- |
| `OMP_RETRY_TAG` | `[INF]` | Substring a model's display name must contain to get infinite retry |
| `OMP_RETRY_BASE_DELAY_MS` | `1000` | First retry ceiling; doubles per consecutive failure |
| `OMP_RETRY_MAX_DELAY_MS` | `300000` | Local backoff ceiling (5 minutes) |
| `OMP_RETRY_AUX_TIMEOUT_MS` | `300000` | Wall-clock limit for each tagged non-conversation request, including provider retries |

## Notes

- Covers any provider error raised before any response content is streamed
  (429/5xx, transport drops, malformed/empty upstream responses, JSON parse
  errors, `x-should-retry: false`, etc.).
- Provider hooks are installed from the session's model registry at
  `session_start`, so providers/models added after the session started take
  effect on the next session.
- A failure after content has been streamed is passed through so omp's own
  replay-safety/retry handling decides; replaying there would duplicate output.
- Uses built-in API adapters, preserving model metadata, auth, and idle timeouts.
  For opted-in conversation requests, the extension owns transient retries and
  sets `maxHttpAttempts: 1` to avoid nested HTTP retry budgets in adapters that
  support it (Anthropic Messages and OpenAI Chat Completions/Responses).
  Other adapters may retain internal recovery behavior.
- Auxiliary requests keep the caller's native HTTP budget and retry callbacks.
  A one-attempt budget does **not** identify a probe: active conversation turns
  can also use it. Probes without a conversation routing ID never enter the
  infinite loop. Custom `providerRetryWait` hooks also govern extension waits.
- Conversation routing uses the active session's exact ID, not prompt text or
  ID suffixes. Side-request parents and native-compaction controls exclude a
  request even when it shares the conversation ID. Custom provider-session IDs
  not matching an active session safely bypass infinite retry.
- The auxiliary deadline applies to compaction, side requests, probes, and
  unrecognized routing IDs on tagged models. Expiry aborts the transport and
  returns a timeout **error**, allowing omp's maintenance fallback to run.
  Earlier caller cancellation remains cancellation. The deadline is per provider
  stream, not a budget across all of omp's fallback methods. Positive timeout
  values are capped at the platform timer limit; zero/invalid values use the default.
- Valid `retry-after-ms` and `Retry-After` headers (seconds or HTTP dates) set a
  minimum wait, even beyond the local backoff ceiling. Invalid values are ignored;
  expired dates do not shorten the local backoff. Long waits remain cancellable.
- While retrying, the session footer shows the last failure, the next retry's
  local time, and Escape to stop. It switches to “requesting” during the attempt
  and clears when output starts, the request finishes, or the session changes.
  Ending a turn, switching sessions, or shutting down cancels its outstanding
  conversation requests. Cancellation returns promptly even if a transport or
  custom retry wait ignores its abort signal, preserving any output already sent.
  Headless subagents report retries through omp's provider-retry observer instead
  of writing into another session's terminal. Logger, UI, and retry-observer
  failures cannot interrupt provider recovery.
- Retry logs include a per-request correlation ID, session, status when available,
  sanitized failure reason, attempt duration, and next retry time. Recovery and
  cancellation are logged with the same ID. Credentials, URLs, and terminal
  control characters are removed from diagnostic reasons.
