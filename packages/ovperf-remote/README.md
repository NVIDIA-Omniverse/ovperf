# ovperf-remote

## Before installation or external downloads

Read this notice before installing dependencies or running remote setup that retrieves packages, tools or workload materials on a host.

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

Remote execution for ovperf: the `ovperf-remote` command (`ovperf.remote_cli`),
the SSH transport and run aggregation (`ovperf.remote`), the executor plugin
interface and registry (`ovperf.executors`, entry-point group
`ovperf.executors`), failed-test summaries (`ovperf.run_failures`), log-safe
command display (`ovperf.command_display`) and the pytest plugin that picks
each job's test. The package page, [README.pypi.md](README.pypi.md), has the
short introduction; usage, settings and what a run does on workers are in
[docs/reference.md](docs/reference.md); changes are in
[CHANGELOG.md](CHANGELOG.md).

Requires Python 3.10+. Archive collection needs `tarfile.data_filter`,
supplied by 3.10.12+, 3.11.4+, 3.12+, or equivalent vendor backports; missing
support fails before extraction. Initial package qualification targets
3.10–3.13.

## License

Licensed under Apache-2.0. See [LICENSE](LICENSE).

## Contributions

This project is currently not accepting contributions.
