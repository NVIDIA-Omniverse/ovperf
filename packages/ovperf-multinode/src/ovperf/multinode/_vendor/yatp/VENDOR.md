# Vendored YATP

Copied from `yatp/` in
NVIDIA's YATP source repository, which is not public, at commit `6670109ff09c7263b09171f50aad540d855db1a3`,
the latest `main` fetched on 2026-11-04. Upstream package version: 0.2.0.
Its latest package change is `acc3d4fb1da1449ea7e21c8bdb720fb1f884dab4`.

This copy includes all Python modules and web assets from `src/yatp/`, the
Apache-2.0 `LICENSE` and `NOTICE`, `docs/contract.md`, and the standalone
`include/yatp/profile_span.h` helper. Upstream development tests, packaging and
internal documentation are not installed. No third-party runtime dependencies
are required.

OVPerf imports the copy as `ovperf.multinode._vendor.yatp` to avoid collisions
with the unrelated `yatp` distribution on PyPI and independent upstream installs.
The behavioral patch is in `live.py`: resource lookup uses `__package__` to
find the bundled HTML. `live.py` and `match.py` also have local file-level
copyright attribution from the upstream NOTICE. All NVIDIA source headers now
use the same SPDX copyright form, including "All rights reserved.", and retain
the Apache-2.0 license identifier. These local header normalizations are listed
per file in the patch manifest; the upstream source pin and LICENSE are
preserved. The NOTICE keeps its copyright line and its attribution; one line
of it now describes the NVIDIA project the code derives from instead of naming
that project's repository, which is not public (also in the patch manifest).
The upstream data formats are unchanged.

`VENDOR.json` records the source commit, version, patches and SHA-256 of each
copied file after those patches. `spans.yatp_linker()` records this provenance and
detects subsequent local edits in both editable and wheel installs.

To update, copy the same paths from the latest upstream source, preserve the
license, reapply the namespace, attribution and NOTICE wording patches, and
regenerate the manifest hashes. Run the package's tests and the isolated wheel
and sdist checks without any separate YATP distribution installed, and review
the local `live.py` resource patch again. Keep the compatibility extra
`ovperf-multinode[yatp]` empty.
