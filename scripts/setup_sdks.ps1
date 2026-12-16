# Idempotent wrapper to install NVIDIA DLSS SDK, Vulkan headers, and DLSS 5 models/runtime.
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)
$ErrorActionPreference = "Stop"
& python (Join-Path $PSScriptRoot "setup_sdks.py") @ExtraArgs
exit $LASTEXITCODE
