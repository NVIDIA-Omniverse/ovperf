# Measurement changelog: runner

Changes to the **runner** (collector, pytest plugin, timing, capture) that alter
what any benchmark's numbers mean, e.g. what `execution_time_s` spans, how
collector metrics are windowed, or what a capture adds. These apply to every
test the runner executes, so they are stamped as `measurement_runner_version`
alongside each test's library version. Changes inside one library's benchmarks
go in the `MEASUREMENT_CHANGELOG.md` beside those benchmarks instead (see
`ovperf.measurement_version`). Entries are level-2 headings:
`## runner vN -- Title`.

## runner v1 -- Baseline

Runner measurement behaviour as it was before versioning was introduced.
