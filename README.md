# OVPerf

OVPerf is a toolkit for benchmarking NVIDIA Omniverse workloads. Use it to run
repeatable performance tests and record what the host, GPU, and application are
doing during a measured interval. You can also coordinate a benchmark across machines, or explore an existing Nsight Systems capture.

## Package guides

| Package | Version | What you can do with it |
| --- | --- | --- |
| [ovperf-runner](packages/ovperf-runner/README.md) | 0.1.6 | Discover and run performance tests with pytest, record measurements, and write reports. Try the [example test](packages/ovperf-runner/README.md#quick-start). |
| [ovperf-remote](packages/ovperf-remote/README.md) | 0.1.3 | Run commands on a remote machine and retrieve benchmark logs and reports. See the [quick start](packages/ovperf-remote/README.pypi.md#quick-start). |
| [ovperf-multinode](packages/ovperf-multinode/README.md) | 0.1.3 | Coordinate cooperating processes or containers across Linux hosts and align their measurements. Start with [writing a recipe](packages/ovperf-multinode/README.md#writing-a-recipe). |
| [ovperf-profile-generator](packages/ovperf-profile-generator/README.md) | 0.1.10 | Turn a recorded Nsight Systems trace (`.nsys-rep`) into an interactive profile you can browse locally. See the [conversion example](packages/ovperf-profile-generator/README.pypi.md#quick-start). |

The [changelog](CHANGELOG.md) records when package sources were added here.
The [snapshot version](VERSION.md) and [manifest](public-manifest.json) describe this source snapshot.
