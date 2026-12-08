# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$archive = 'llvm-mingw-20260908-ucrt-x86_64.zip'
Invoke-WebRequest "https://github.com/mstorsjo/llvm-mingw/releases/download/20260908/$archive" -OutFile $archive -UseBasicParsing
if ((Get-FileHash $archive -Algorithm SHA256).Hash.ToLower() -ne '1bcf74d06b724aeecaa6412ca85f5b26fb1da770e7cdcefa9263c9c5c3ad34b6') {
    throw 'Toolchain checksum mismatch'
}
Expand-Archive $archive -DestinationPath tools
"$pwd/tools/llvm-mingw-20260908-ucrt-x86_64/bin" | Out-File -FilePath $env:GITHUB_PATH -Encoding utf8 -Append
