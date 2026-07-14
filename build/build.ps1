param(
    [ValidatePattern('^[A-Za-z0-9._-]+$')]
    [string]$Name = "DeepSeekWriterStudio"
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$PyInstallerConfig = Join-Path $ProjectRoot "build\pyinstaller-cache"

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Project virtual environment is missing: $Python"
}

$PreviousExecutableName = $env:DEEPSEEK_WRITER_EXE_NAME
$PreviousPyInstallerConfig = $env:PYINSTALLER_CONFIG_DIR
try {
    $env:DEEPSEEK_WRITER_EXE_NAME = $Name
    $env:PYINSTALLER_CONFIG_DIR = $PyInstallerConfig
    & $Python -m PyInstaller `
        --clean `
        --noconfirm `
        --distpath (Join-Path $ProjectRoot "build\dist") `
        --workpath (Join-Path $ProjectRoot "build\work") `
        (Join-Path $ProjectRoot "build\DeepSeekWriterStudio.spec")
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller failed with exit code $LASTEXITCODE."
    }
}
finally {
    $env:DEEPSEEK_WRITER_EXE_NAME = $PreviousExecutableName
    $env:PYINSTALLER_CONFIG_DIR = $PreviousPyInstallerConfig
}

$Output = Join-Path $ProjectRoot "build\dist\$Name\$Name.exe"
if (-not (Test-Path -LiteralPath $Output)) {
    throw "PyInstaller did not create the expected executable: $Output"
}
$RuntimeDirectory = Join-Path $ProjectRoot "build\dist\$Name\_internal"
if (-not (Test-Path -LiteralPath $RuntimeDirectory -PathType Container)) {
    throw "PyInstaller did not create the expected runtime directory: $RuntimeDirectory"
}
Write-Host "Built: $Output"
Write-Host "Keep the complete '$Name' directory together when copying or distributing the application."
