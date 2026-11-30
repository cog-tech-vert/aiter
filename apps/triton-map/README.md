# aiter Triton map

A standalone Devin App for exploring ROCm/aiter Triton and Gluon issues by kernel family. It does not modify aiter's Python package, kernels, CI or GPU dependencies.

## Run

Requires Node.js 22+, npm, and an authenticated GitHub CLI (`gh`) with read access to ROCm/aiter and cog-tech-vert/aiter. GitHub credentials stay server-side; none are embedded in the frontend or snapshot.

```sh
cd apps/triton-map
npm ci
npm run build
PORT=4173 npm start
```

The production server serves the Vite build and the issue API on one port. The app is designed for the authenticated Devin Apps proxy, not public deployment. It starts with the bundled, timestamped snapshot and refreshes from GitHub immediately and every 15 minutes. Manual refresh shares a one-minute server-side cooldown. Concurrent refreshes are coalesced. A failed refresh preserves the last successful snapshot and displays an error; snapshots over an hour old show a stale-data notice.

Runtime snapshots are written atomically to `.cache/snapshot.json`, outside the build directory and excluded from git. `npm run sync` explicitly updates the bundled seed snapshot. All GitHub operations are read-only. Issue enumeration refuses to replace the snapshot if the 10,000-issue safety cap is reached.

For development, run the production API server on port 4173 and `npm run dev` on another port. Vite proxies `/api` to the production API. Do not deploy Vite's development server.

## Data semantics

- **Scope:** every open issue with “Triton” or “Gluon” in labels, title or body, including cross-backend reports. The seed scan includes all 771 upstream issues, not only one search page or labelled issues. Closed-as-completed matching issues are retained as historical fixed status; duplicate and not-planned closures are excluded. Issues without either term are outside this explicit scope.
- **Family:** a single primary family, inferred by title keywords with explicit Triton source paths as a fallback. A cross-cutting issue is not counted twice. “Other kernels” prevents uncategorized matches from disappearing.
- **Severity:** an inferred technical triage signal, not an upstream label or verified business-impact judgment. Explicit priority labels take precedence; hangs, memory faults or corruption signal critical, incorrect output or broken execution high, performance or uncertain impact medium, features and maintenance low. A family's color is its highest visible severity. Methodology is available in the app.
- **Status:** open is upstream-open without a tracked active fix. In progress is upstream-open with an open linked Devin PR or explicit work-in-progress label. Assignment alone does not indicate progress. Fixed means the upstream issue was closed with the completed reason, not an independently validated fix. Fork merges never close upstream issues automatically.
- **PR attribution:** five explicit mappings connect the Bot's fork PRs to upstream issues. PR 8 is a GEMM split-K follow-up without its own upstream issue and is never counted as an issue. No writes are made to upstream GitHub.
- **Filters:** search, severity and architecture filters recalculate the chart and issue lists. Architecture is a textual mention in the report, not a verified compatibility statement. The overview totals always remain repository-wide. Bubble area is proportional to visible issue count, not diameter.

The app has a bubble map, an accessible issue table, a contribution gallery and keyboard-accessible family/status drilldowns. The install manifest uses PNG icons and authenticated manifest fetching. No service worker is registered because Devin Apps do not support them.

## Verification

```sh
npm test
npm run build
npm audit
```

Unit checks cover inclusion, source state partitions, progress attribution, fork-merge semantics, non-planned closures, the issue-free follow-up, family fallback and bundled data integrity. Browser verification covers bubble selection, status drilldowns, search, filters, real issue/PR targets, refresh, empty states, keyboard use and responsive layout.

## Deployment

Use `deploy_devin_app` with name `aiter-triton-map`, display name `aiter Triton map`, the app directory, `PORT=4173 npm start` and port 4173. For later versions use a different port, deploy the same app name, allow the proxy handover to settle, then stop only the old server process. The app lives on its managing session's machine: visits wake a sleeping session; archiving or ending the managing session takes the app offline.
