# Disposable native Windows runner only. Never opens a microphone.
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
if ($env:GITHUB_ACTIONS -ne 'true' -or $env:RUNNER_OS -ne 'Windows') {
    throw 'Installer qualification must run on a disposable Windows Actions runner.'
}
$root = Split-Path -Parent $PSScriptRoot
$release = Join-Path $root 'windows-release'
$setup = Join-Path $release 'Q1-Acoustic-Studio-Setup-x64.exe'
$install = Join-Path $env:RUNNER_TEMP ("Q1 Installed " + [guid]::NewGuid())
$log = Join-Path $release 'installer-acceptance.txt'
function Assert([bool]$condition, [string]$message) {
    if (-not $condition) { throw $message }
    "PASS: $message" | Tee-Object -FilePath $log -Append
}
function Run-Checked([string]$file, [string[]]$arguments) {
    $p = Start-Process -FilePath $file -ArgumentList $arguments -PassThru -Wait
    if ($p.ExitCode -ne 0) { throw "$file failed with exit code $($p.ExitCode)" }
}
# Data outside the installation must be retained by the uninstaller.
$markerName = 'Q1-CI-' + [guid]::NewGuid().ToString() + '.txt'
$captures = Join-Path $env:USERPROFILE 'Q1-OUTPUT'
$prefs = Join-Path $env:LOCALAPPDATA 'VTM-Q1'
$markers = @((Join-Path $captures $markerName), (Join-Path $prefs $markerName))
try {
    Assert (Test-Path -LiteralPath $setup -PathType Leaf) 'Setup executable exists'
    foreach ($dir in @($captures,$prefs)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
    foreach ($marker in $markers) { Set-Content -LiteralPath $marker -Value 'preserve during uninstall' -Encoding UTF8 }
    Run-Checked $setup @('/VERYSILENT','/SUPPRESSMSGBOXES','/NORESTART','/SP-',"/DIR=`"$install`"","/LOG=`"$release\install.log`"")
    $exe = Join-Path $install 'Q1-Acoustic-Studio.exe'
    Assert (Test-Path -LiteralPath $exe -PathType Leaf) 'Installed application executable exists'
    $shortcut = Join-Path ([Environment]::GetFolderPath('Programs')) 'VTM Labs\Q1 Acoustic Studio\Q1 Acoustic Studio.lnk'
    Assert (Test-Path -LiteralPath $shortcut -PathType Leaf) 'Start menu shortcut exists'
    $link = (New-Object -ComObject WScript.Shell).CreateShortcut($shortcut)
    Assert ($link.TargetPath -eq $exe) 'Start menu shortcut targets installed executable'
    $smoke = Join-Path $release 'installed-smoke.txt'
    $oldPath = $env:PATH
    try {
        # No Python or development tools available from PATH during app launch.
        $env:PATH = "$env:SystemRoot\System32;$env:SystemRoot"
        Run-Checked $exe @('--self-test',"`"$smoke`"")
    } finally { $env:PATH = $oldPath }
    Assert ((Get-Content -Raw -LiteralPath $smoke).Contains('gate check passed')) 'Installed application completed Tk synthetic capture and gate check without system Python'
    $uninstaller = Join-Path $install 'unins000.exe'
    Assert (Test-Path -LiteralPath $uninstaller -PathType Leaf) 'Uninstaller exists'
    Run-Checked $uninstaller @('/VERYSILENT','/SUPPRESSMSGBOXES','/NORESTART',"/LOG=`"$release\uninstall.log`"")
    Assert (-not (Test-Path -LiteralPath $exe)) 'Application removed'
    Assert (-not (Test-Path -LiteralPath $shortcut)) 'Start menu shortcut removed'
    foreach ($marker in $markers) {
        Assert ((Get-Content -Raw -LiteralPath $marker).Trim() -eq 'preserve during uninstall') 'User capture/settings marker preserved'
    }
    'PASS: installer lifecycle completed; no real microphone opened.' | Tee-Object -FilePath $log -Append
} finally {
    foreach ($marker in $markers) {
        if (Test-Path -LiteralPath $marker) { Remove-Item -LiteralPath $marker }
    }
}
