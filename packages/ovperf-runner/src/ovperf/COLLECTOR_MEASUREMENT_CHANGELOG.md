# Measurement changelog: collector

> **Location.** This changelog describes ovperf-collector releases but ships with
> the runner, which stamps its version on every test. It may move into the
> collector package later.

Changes to **ovperf-collector** (recorded here, in the runner package, so the
collector package itself is untouched) that alter what a collected metric means (sampling,
windowing, how CPU/memory/GPU values are computed). Add an entry only for those, not
for every release: the installed release is recorded separately on each test as
`dependency.ovperf-collector.version`. This is stamped on every test as
`measurement_collector_version`. The version is not derived from the installed
collector; bump it here when a supported collector release changes a metric's meaning.
Entries are level-2 headings: `## collector vN -- Title`.

## collector v1 -- Baseline

Collector measurement behaviour as it was before versioning was introduced
(releases up to and including 0.4.6).
