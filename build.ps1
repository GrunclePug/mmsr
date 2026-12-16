<#
.SYNOPSIS
    Builds (or runs) the viewer, with DLSS when this machine can compile it.

.DESCRIPTION
    DLSS is optional and awkward to build: `dlss_wgpu`'s build script runs
    bindgen over NGX's C headers, so it needs the NVIDIA DLSS SDK, the Vulkan
    SDK, clang, AND the MSVC developer environment -- without the last one
    clang cannot find `wchar.h` and the build fails with an error that reads
    like a missing SDK rather than a missing environment.

    Rather than making every caller remember to prefix with vcvars64.bat, this
    script detects what is present and does the right thing:

      - all prerequisites found -> builds with `--features dlss`, inside the
        MSVC environment
      - anything missing        -> builds without DLSS, and says which piece
                                   was missing

    So `.\build.ps1` is always correct, on this machine or a fresh checkout.

.PARAMETER Run
    Run the viewer after building, forwarding any remaining arguments to it.

.PARAMETER Test
    Run the test suite instead of building. Uses the same DLSS environment
    detection the build needs: the dlss_wgpu build script requires the MSVC
    INCLUDE paths, so a bare `cargo test --features dlss` fails to compile.

.PARAMETER Clippy
    Run clippy instead of building, in the same DLSS environment.

.PARAMETER NoDlss
    Force a build without DLSS even when the prerequisites are present, for
    A/B comparison against the DLSS path.

.PARAMETER DebugProfile
    Build the debug profile instead of release. (Named DebugProfile because
    PowerShell reserves -Debug as a common parameter.)

.EXAMPLE
    .\build.ps1
    Build with DLSS if possible.

.EXAMPLE
    .\build.ps1 -Run -- --renderer splats --limit 200
    Build and run, passing the rest to the viewer.

.EXAMPLE
    .\build.ps1 -Run -NoDlss -- --renderer splats --benchmark 10
    The same run without DLSS, to compare against.
#>
[CmdletBinding()]
param(
    [switch]$Run,
    [switch]$Test,
    [switch]$Clippy,
    [switch]$NoDlss,
    [switch]$DebugProfile,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ViewerArgs
)

$ErrorActionPreference = 'Stop'
$viewerRoot = $PSScriptRoot

# --- Locate the DLSS prerequisites -------------------------------------------
#
# Each of these is reported individually rather than as one pass/fail, because
# "DLSS is off" is far less actionable than "DLSS is off because clang is not
# installed".

function Find-VcVars {
    # vswhere is the supported way to locate an install; the hardcoded paths
    # are a fallback for machines where the installer is absent.
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $root = & $vswhere -latest -products * `
            -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
            -property installationPath 2>$null
        if ($root) {
            $candidate = Join-Path $root 'VC\Auxiliary\Build\vcvars64.bat'
            if (Test-Path $candidate) { return $candidate }
        }
    }
    foreach ($edition in 'Enterprise', 'Professional', 'Community', 'BuildTools') {
        $candidate = "${env:ProgramFiles}\Microsoft Visual Studio\2022\$edition\VC\Auxiliary\Build\vcvars64.bat"
        if (Test-Path $candidate) { return $candidate }
    }
    return $null
}

function Find-Clang {
    $onPath = Get-Command clang -ErrorAction SilentlyContinue
    if ($onPath) { return Split-Path $onPath.Source -Parent }
    foreach ($candidate in "${env:ProgramFiles}\LLVM\bin", "${env:ProgramFiles(x86)}\LLVM\bin") {
        if (Test-Path (Join-Path $candidate 'clang.exe')) { return $candidate }
    }
    return $null
}

$ExpectedDlssSdkVersion = '310.4.0'

function Format-Win32Arg {
    param([string]$Value)
    if ($null -eq $Value -or $Value.Length -eq 0) { return '""' }
    if ($Value -notmatch '[\s"]') { return $Value }
    # Follow Windows CRT CommandLineToArgvW quoting rules: double backslashes
    # before embedded quotes and before the closing quote.
    $escaped = [regex]::Replace($Value, '(\\*)"', '$1$1\"')
    $escaped = [regex]::Replace($escaped, '(\\+)$', '$1$1')
    return "`"$escaped`""
}

function Invoke-ProcessCaptured {
    param(
        [string]$FilePath,
        [string[]]$ArgumentList,
        [string]$WorkingDirectory = $null,
        [hashtable]$Environment = $null
    )
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $FilePath
    $psi.Arguments = (($ArgumentList | ForEach-Object { Format-Win32Arg $_ }) -join ' ')
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    if ($WorkingDirectory) {
        $psi.WorkingDirectory = $WorkingDirectory
    }
    if ($Environment) {
        foreach ($entry in $Environment.GetEnumerator()) {
            $psi.EnvironmentVariables[$entry.Key] = [string]$entry.Value
        }
    }
    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi
    try {
        [void]$proc.Start()
        $stdoutTask = $proc.StandardOutput.ReadToEndAsync()
        $stderrTask = $proc.StandardError.ReadToEndAsync()
        $proc.WaitForExit()
        return [pscustomobject]@{
            ExitCode = $proc.ExitCode
            StdOut   = $stdoutTask.GetAwaiter().GetResult()
            StdErr   = $stderrTask.GetAwaiter().GetResult()
        }
    } finally {
        $proc.Dispose()
    }
}

function Get-VcVarsEnvironment {
    param([string]$VcVars)
    if (-not $VcVars) { return $null }
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $envLines = & cmd.exe /d /s /c "`"$VcVars`" >nul 2>&1 && set"
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($exitCode -ne 0) {
        return $null
    }
    $envMap = New-Object System.Collections.Hashtable([System.StringComparer]::OrdinalIgnoreCase)
    foreach ($line in $envLines) {
        if (-not ($line -is [string])) { continue }
        $sep = $line.IndexOf('=')
        if ($sep -gt 0) {
            $name = $line.Substring(0, $sep)
            $value = $line.Substring($sep + 1)
            $envMap[$name] = $value
        }
    }
    return $envMap
}

function Get-UsesStaticCrt {
    param([string]$ViewerRoot)
    # Ask Cargo itself what `#[cfg(target_feature = "crt-static")]` evaluates to
    # for a build script run from `$ViewerRoot`. This matches dlss_wgpu's
    # build.rs across CARGO_ENCODED_RUSTFLAGS, RUSTFLAGS, CARGO_TARGET_*_RUSTFLAGS,
    # CARGO_BUILD_RUSTFLAGS, CARGO_BUILD_TARGET, and .cargo/config.toml without
    # invoking a linker (`compile_error!` stops rustc before codegen).
    $cargoCmd = Get-Command cargo -ErrorAction SilentlyContinue
    if ($cargoCmd) {
        $probeDir = Join-Path ([System.IO.Path]::GetTempPath()) ("spatial_viewer_crt_probe_" + [guid]::NewGuid().ToString('N'))
        try {
            New-Item -ItemType Directory -Path $probeDir -Force | Out-Null
            $manifestPath = Join-Path $probeDir 'Cargo.toml'
            $buildRsPath = Join-Path $probeDir 'build.rs'
            $libRsPath = Join-Path $probeDir 'lib.rs'
            $targetDir = Join-Path $probeDir 'target'

            $manifestLines = @(
                '[package]',
                'name = "spatial_viewer_crt_probe"',
                'version = "0.1.0"',
                'edition = "2021"',
                'build = "build.rs"',
                '',
                '[lib]',
                'path = "lib.rs"'
            )
            $buildRsLines = @(
                '#[cfg(target_feature = "crt-static")]',
                'compile_error!("DLSS_CRT_PROBE=STATIC");',
                '#[cfg(not(target_feature = "crt-static"))]',
                'compile_error!("DLSS_CRT_PROBE=DYNAMIC");',
                'fn main() {}'
            )
            Set-Content -LiteralPath $manifestPath -Encoding Ascii -Value ($manifestLines -join "`n")
            Set-Content -LiteralPath $buildRsPath -Encoding Ascii -Value ($buildRsLines -join "`n")
            Set-Content -LiteralPath $libRsPath -Encoding Ascii -Value ''

            $result = Invoke-ProcessCaptured -FilePath $cargoCmd.Source -WorkingDirectory $ViewerRoot -ArgumentList @(
                'check', '--offline', '--manifest-path', $manifestPath, '--target-dir', $targetDir
            )
            $combined = "$($result.StdOut)`n$($result.StdErr)"
            if ($combined -match 'DLSS_CRT_PROBE=STATIC') { return $true }
            if ($combined -match 'DLSS_CRT_PROBE=DYNAMIC') { return $false }
        } catch {
            # Fall through to env-precedence fallback below.
        } finally {
            Remove-Item -LiteralPath $probeDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }

    # Fallback if Cargo could not be probed: honor Cargo's documented env
    # precedence (CARGO_ENCODED_RUSTFLAGS overrides RUSTFLAGS, which overrides
    # target/build env flags) and inspect the last +/-crt-static toggle.
    $effective = $null
    if (Test-Path Env:CARGO_ENCODED_RUSTFLAGS) {
        $effective = $env:CARGO_ENCODED_RUSTFLAGS -replace ([char]0x1f), ' '
    } elseif (Test-Path Env:RUSTFLAGS) {
        $effective = $env:RUSTFLAGS
    } elseif (Test-Path Env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS) {
        $effective = $env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS
    } elseif (Test-Path Env:CARGO_BUILD_RUSTFLAGS) {
        $effective = $env:CARGO_BUILD_RUSTFLAGS
    }
    if (-not $effective) { return $false }
    $crtMatches = [regex]::Matches($effective, '([+-])crt-static\b')
    if ($crtMatches.Count -eq 0) { return $false }
    return ($crtMatches[$crtMatches.Count - 1].Groups[1].Value -eq '+')
}

function Test-DlssWrapperHeaders {
    param(
        [string]$DlssRoot,
        [string]$VulkanSdk,
        [string]$ClangDir,
        [hashtable]$VcEnv
    )
    $clangExe = Join-Path $ClangDir 'clang.exe'
    if (-not (Test-Path $clangExe)) {
        return [pscustomobject]@{
            Ok     = $false
            Reason = "clang.exe not found in '$ClangDir'"
        }
    }
    $probeFile = Join-Path ([System.IO.Path]::GetTempPath()) ("spatial_viewer_dlss_wrapper_" + [guid]::NewGuid().ToString('N') + '.h')
    try {
        # Exact include list from dlss_wgpu 2.0.0's src/wrapper.h so Clang
        # validates the full direct + transitive include chain.
        $wrapperLines = @(
            '#include <vulkan/vulkan.h>',
            '#include <nvsdk_ngx_helpers.h>',
            '#include <nvsdk_ngx_helpers_dlssd.h>',
            '#include <nvsdk_ngx_helpers_vk.h>',
            '#include <nvsdk_ngx_helpers_dlssd_vk.h>'
        )
        Set-Content -LiteralPath $probeFile -Encoding Ascii -Value ($wrapperLines -join "`n")

        $probeEnv = New-Object System.Collections.Hashtable([System.StringComparer]::OrdinalIgnoreCase)
        foreach ($entry in $VcEnv.GetEnumerator()) {
            $probeEnv[$entry.Key] = $entry.Value
        }
        $currentPath = if ($probeEnv.ContainsKey('PATH')) { [string]$probeEnv['PATH'] } else { $env:PATH }
        if ($currentPath -notlike "*$ClangDir*") {
            $probeEnv['PATH'] = "$ClangDir;$currentPath"
        }

        $result = Invoke-ProcessCaptured -FilePath $clangExe -Environment $probeEnv -ArgumentList @(
            '-fsyntax-only',
            '-x', 'c',
            $probeFile,
            "-I$(Join-Path $DlssRoot 'include')",
            "-I$(Join-Path $VulkanSdk 'Include')"
        )
        if ($result.ExitCode -eq 0) {
            return [pscustomobject]@{
                Ok     = $true
                Reason = $null
            }
        }
        $firstError = ($result.StdErr -split "`r?`n" | Where-Object { $_ -match '(?:fatal )?error:' } | Select-Object -First 1)
        if (-not $firstError) {
            $firstError = ($result.StdErr -split "`r?`n" | Where-Object { $_.Trim().Length -gt 0 } | Select-Object -First 1)
        }
        if (-not $firstError) {
            $firstError = "clang exited with code $($result.ExitCode)"
        }
        return [pscustomobject]@{
            Ok     = $false
            Reason = "NVIDIA DLSS SDK at '$DlssRoot' failed wrapper header check ($($firstError.Trim()))"
        }
    } finally {
        Remove-Item -LiteralPath $probeFile -Force -ErrorAction SilentlyContinue
    }
}

function Test-DlssSdkCompatibility {
    param(
        [string]$Root,
        [bool]$UsesStaticCrt,
        [string]$ClangDir = $null,
        [string]$VulkanSdk = $null,
        [hashtable]$VcEnv = $null
    )
    if (-not $Root) { return $null }

    # Core and direct NGX headers required by dlss_wgpu's wrapper.h.
    $requiredHeaders = @(
        'include\nvsdk_ngx.h',
        'include\nvsdk_ngx_defs.h',
        'include\nvsdk_ngx_params.h',
        'include\nvsdk_ngx_vk.h',
        'include\nvsdk_ngx_helpers.h',
        'include\nvsdk_ngx_helpers_dlssd.h',
        'include\nvsdk_ngx_helpers_vk.h',
        'include\nvsdk_ngx_helpers_dlssd_vk.h'
    )
    $missingHeaders = @($requiredHeaders | Where-Object { -not (Test-Path (Join-Path $Root $_)) })
    if ($missingHeaders.Count -eq $requiredHeaders.Count) {
        return $null
    }
    if ($missingHeaders.Count -gt 0) {
        return [pscustomobject]@{
            Path       = $Root
            Compatible = $false
            Reason     = "NVIDIA DLSS SDK at '$Root' is missing required headers ($($missingHeaders -join ', '))"
        }
    }

    # Match dlss_wgpu's exact CRT-dependent static link library selection
    # (nvsdk_ngx_s.lib under +crt-static, nvsdk_ngx_d.lib by default).
    $requiredLinkLib = if ($UsesStaticCrt) { 'nvsdk_ngx_s.lib' } else { 'nvsdk_ngx_d.lib' }
    $linkLibPath = Join-Path $Root "lib\Windows_x86_64\x64\$requiredLinkLib"
    if (-not (Test-Path $linkLibPath)) {
        return [pscustomobject]@{
            Path       = $Root
            Compatible = $false
            Reason     = "NVIDIA DLSS SDK at '$Root' is missing lib\Windows_x86_64\x64\$requiredLinkLib required for this CRT configuration (requires v$ExpectedDlssSdkVersion)"
        }
    }

    $dll = Join-Path $Root 'lib\Windows_x86_64\rel\nvngx_dlss.dll'
    if (-not (Test-Path $dll)) {
        return [pscustomobject]@{
            Path       = $Root
            Compatible = $false
            Reason     = "NVIDIA DLSS SDK at '$Root' is missing lib\Windows_x86_64\rel\nvngx_dlss.dll (dlss_wgpu 2.0.0 requires v$ExpectedDlssSdkVersion)"
        }
    }

    $ver = (Get-Item $dll).VersionInfo
    $detected = "$($ver.FileMajorPart).$($ver.FileMinorPart).$($ver.FileBuildPart)"
    if (-not ($ver.FileMajorPart -eq 310 -and $ver.FileMinorPart -eq 4 -and $ver.FileBuildPart -eq 0)) {
        return [pscustomobject]@{
            Path       = $Root
            Compatible = $false
            Reason     = "incompatible NVIDIA DLSS SDK v$detected at '$Root' (dlss_wgpu 2.0.0 requires v$ExpectedDlssSdkVersion; checkout tag v$ExpectedDlssSdkVersion)"
        }
    }

    # When clang, the Vulkan SDK, and MSVC headers are available, validate the
    # full transitive include chain of dlss_wgpu's wrapper.h with clang itself.
    if ($ClangDir -and $VulkanSdk -and $VcEnv) {
        $headerCheck = Test-DlssWrapperHeaders -DlssRoot $Root -VulkanSdk $VulkanSdk -ClangDir $ClangDir -VcEnv $VcEnv
        if (-not $headerCheck.Ok) {
            return [pscustomobject]@{
                Path       = $Root
                Compatible = $false
                Reason     = $headerCheck.Reason
            }
        }
    }

    return [pscustomobject]@{
        Path       = $Root
        Compatible = $true
        Reason     = $null
    }
}

function Find-DlssSdk {
    param(
        [bool]$UsesStaticCrt,
        [string]$ClangDir = $null,
        [string]$VulkanSdk = $null,
        [hashtable]$VcEnv = $null
    )
    # The env var wins; otherwise look where it is conventionally cloned.
    # Validate headers, transitive include chain, CRT link library, and exact
    # SDK version (v310.4.0 for dlss_wgpu 2.0.0) because newer NGX headers
    # change struct layouts and fail bindgen/rustc.
    if ($env:DLSS_SDK) {
        $checked = Test-DlssSdkCompatibility -Root $env:DLSS_SDK -UsesStaticCrt $UsesStaticCrt -ClangDir $ClangDir -VulkanSdk $VulkanSdk -VcEnv $VcEnv
        if ($checked) { return $checked }
        return [pscustomobject]@{
            Path       = $null
            Compatible = $false
            Reason     = "DLSS_SDK='$env:DLSS_SDK' is missing NVIDIA DLSS SDK v$ExpectedDlssSdkVersion headers"
        }
    }

    $firstIncompatible = $null
    $localSdk = Join-Path $viewerRoot '.sdks\dlss'
    foreach ($candidate in $localSdk, "$env:USERPROFILE\SDKDLSS", 'C:\SDK\DLSS', "$env:USERPROFILE\DLSS") {
        $checked = Test-DlssSdkCompatibility -Root $candidate -UsesStaticCrt $UsesStaticCrt -ClangDir $ClangDir -VulkanSdk $VulkanSdk -VcEnv $VcEnv
        if (-not $checked) { continue }
        if ($checked.Compatible) { return $checked }
        if (-not $firstIncompatible) { $firstIncompatible = $checked }
    }
    if ($firstIncompatible) { return $firstIncompatible }
    return [pscustomobject]@{
        Path       = $null
        Compatible = $false
        Reason     = "the NVIDIA DLSS SDK v$ExpectedDlssSdkVersion (set DLSS_SDK)"
    }
}

function Find-VulkanSdk {
    if ($env:VULKAN_SDK -and (Test-Path (Join-Path $env:VULKAN_SDK 'Include\vulkan\vulkan.h'))) {
        return $env:VULKAN_SDK
    }
    $localVk = Join-Path $viewerRoot '.sdks\vulkan'
    if (Test-Path (Join-Path $localVk 'Include\vulkan\vulkan.h')) {
        return $localVk
    }
    # Newest installed version, if the variable is unset.
    $installed = Get-ChildItem 'C:\VulkanSDK' -Directory -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending
    foreach ($candidate in $installed) {
        if (Test-Path (Join-Path $candidate.FullName 'Include\vulkan\vulkan.h')) {
            return $candidate.FullName
        }
    }
    return $null
}

$missing = @()
$dlssSdk = $null
$vulkanSdk = $null
$clangDir = $null
$vcvars = $null
$vcEnv = $null

if (-not $NoDlss) {
    $vulkanSdk = Find-VulkanSdk; if (-not $vulkanSdk) { $missing += 'the Vulkan SDK (set VULKAN_SDK)' }
    $clangDir = Find-Clang;      if (-not $clangDir)  { $missing += 'clang (choco install llvm)' }
    $vcvars = Find-VcVars;       if (-not $vcvars)    { $missing += 'the MSVC build tools' }
    if ($vcvars) {
        $vcEnv = Get-VcVarsEnvironment -VcVars $vcvars
        if (-not $vcEnv) {
            $missing += "a working MSVC developer environment ($vcvars)"
        }
    }
    $usesStaticCrt = Get-UsesStaticCrt -ViewerRoot $viewerRoot
    $dlssCheck = Find-DlssSdk -UsesStaticCrt $usesStaticCrt -ClangDir $clangDir -VulkanSdk $vulkanSdk -VcEnv $vcEnv
    $dlssSdk = if ($dlssCheck.Compatible) { $dlssCheck.Path } else { $null }
    if (-not $dlssSdk) { $missing += $dlssCheck.Reason }
}

$useDlss = (-not $NoDlss) -and ($missing.Count -eq 0)

# --- Assemble the cargo command ----------------------------------------------

$profileArgs = if ($DebugProfile) { @() } else { @('--release') }
$verb = if ($Run) { 'run' } elseif ($Test) { 'test' } elseif ($Clippy) { 'clippy' } else { 'build' }
$cargoArgs = @($verb) + $profileArgs + @('-p', 'spatial_viewer')
if (-not $useDlss) { $cargoArgs += @('--no-default-features') }
if (($Run -or $Test -or $Clippy) -and $ViewerArgs) {
    # Everything after `--` belongs to the viewer, not to cargo.
    $cargoArgs += '--'
    $cargoArgs += ($ViewerArgs | Where-Object { $_ -ne '--' })
}

if ($useDlss) {
    Write-Host "Building WITH DLSS" -ForegroundColor Green
    Write-Host "  DLSS SDK:   $dlssSdk"
    Write-Host "  Vulkan SDK: $vulkanSdk"
    Write-Host "  clang:      $clangDir"
} elseif ($NoDlss) {
    Write-Host "Building without DLSS (-NoDlss)" -ForegroundColor Yellow
} else {
    Write-Host "Building without DLSS; missing $($missing -join ', ')" -ForegroundColor Yellow
    Write-Host "  See DLSS.md for how to install them." -ForegroundColor DarkGray
}

if (-not $useDlss) {
    Push-Location $viewerRoot
    try {
        & cargo @cargoArgs
        exit $LASTEXITCODE
    } finally {
        Pop-Location
    }
}

# --- The DLSS path, inside the MSVC environment ------------------------------
#
# Apply vcvars64.bat's captured environment to this PowerShell process without
# interpolating any user/viewer arguments through cmd.exe (so paths containing
# '&', '|', '^', or '%' are never split or interpreted as shell commands), then
# invoke cargo directly with PowerShell's argument array.

foreach ($entry in $vcEnv.GetEnumerator()) {
    [System.Environment]::SetEnvironmentVariable($entry.Key, [string]$entry.Value, 'Process')
}

$env:DLSS_SDK = $dlssSdk
$env:VULKAN_SDK = $vulkanSdk
if ($env:PATH -notlike "*$clangDir*") { $env:PATH = "$clangDir;$env:PATH" }

Push-Location $viewerRoot
try {
    & cargo @cargoArgs
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
