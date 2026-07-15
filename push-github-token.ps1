[CmdletBinding()]
param(
    [ValidatePattern('^[A-Za-z0-9._/-]+$')]
    [string]$Remote = "origin"
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

function Invoke-GitChecked {
    param(
        [Parameter(Mandatory)]
        [string[]]$Arguments
    )

    & git @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Git command failed with exit code $LASTEXITCODE."
    }
}

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $ProjectRoot

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw "Git is not installed or is not available on PATH."
}

Invoke-GitChecked -Arguments @("rev-parse", "--is-inside-work-tree")
$branch = (& git branch --show-current).Trim()
if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($branch)) {
    throw "Detached HEAD is not supported. Check out a branch before pushing."
}

$remoteUrl = (& git remote get-url $Remote).Trim()
if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($remoteUrl)) {
    throw "The requested Git remote does not exist: $Remote"
}
if ($remoteUrl -notmatch '^https://github\.com/') {
    throw "For token safety, this script only accepts an HTTPS github.com remote."
}
$repositoryFullName = $remoteUrl.Substring("https://github.com/".Length).TrimEnd("/")
if ($repositoryFullName.EndsWith(".git", [StringComparison]::OrdinalIgnoreCase)) {
    $repositoryFullName = $repositoryFullName.Substring(0, $repositoryFullName.Length - 4)
}
if ($repositoryFullName -notmatch '^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$') {
    throw "Could not derive a safe owner/repository name from the Git remote."
}

$workingTree = & git status --porcelain
if ($LASTEXITCODE -ne 0) {
    throw "Could not inspect the Git working tree."
}
if ($workingTree) {
    throw "The working tree is not clean. Commit or discard the listed changes before pushing."
}

Invoke-GitChecked -Arguments @("diff", "--check", "$Remote/$branch..HEAD")

Write-Host "Repository: $remoteUrl"
Write-Host "Branch: $branch"
Write-Host "The token will be used only for this push and will not be saved."
$secureToken = Read-Host "Enter your GitHub Personal Access Token" -AsSecureString

$tokenPointer = [IntPtr]::Zero
$token = $null
$askPassPath = Join-Path ([IO.Path]::GetTempPath()) ("deepseek-writer-askpass-{0}.cmd" -f [guid]::NewGuid())
$previousAskPass = $env:GIT_ASKPASS
$previousTerminalPrompt = $env:GIT_TERMINAL_PROMPT
$previousToken = $env:DEEPSEEK_WRITER_GITHUB_TOKEN
$apiHeaders = $null
$profile = $null
$repository = $null
$githubLogin = $null

try {
    $tokenPointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secureToken)
    $token = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($tokenPointer)
    if ([string]::IsNullOrWhiteSpace($token)) {
        throw "The GitHub token cannot be empty."
    }

    $apiHeaders = @{
        Accept = "application/vnd.github+json"
        Authorization = "Bearer $token"
        "User-Agent" = "DeepSeekWriterStudio-Push"
        "X-GitHub-Api-Version" = "2022-11-28"
    }
    try {
        $profile = Invoke-RestMethod -Uri "https://api.github.com/user" -Headers $apiHeaders -Method Get
    }
    catch {
        throw (
            "GitHub rejected this token. Create a valid Personal Access Token and try again. " +
            "The token value was not logged or saved."
        )
    }
    $githubLogin = [string]$profile.login
    if ($githubLogin -notmatch '^[A-Za-z0-9-]+$') {
        throw "GitHub returned an invalid account login for this token."
    }

    try {
        $repository = Invoke-RestMethod `
            -Uri "https://api.github.com/repos/$repositoryFullName" `
            -Headers $apiHeaders `
            -Method Get
    }
    catch {
        throw (
            "The token cannot access $repositoryFullName. For a fine-grained token, select this repository " +
            "under Repository access. For a classic token, grant the repo scope."
        )
    }
    $canPush = $null -ne $repository.permissions -and [bool]$repository.permissions.push
    Write-Host "Authenticated GitHub account: $githubLogin"
    Write-Host "Repository write role: $canPush"
    if (-not $canPush) {
        throw (
            "GitHub account $githubLogin does not have write access to $repositoryFullName. " +
            "Use a token owned by an account with repository write permission."
        )
    }

    @"
@echo off
setlocal
echo %~1 | %SystemRoot%\System32\findstr.exe /I "Username" >nul
if not errorlevel 1 (
    echo $githubLogin
    exit /b 0
)
echo %DEEPSEEK_WRITER_GITHUB_TOKEN%
"@ | Set-Content -LiteralPath $askPassPath -Encoding ASCII

    $env:DEEPSEEK_WRITER_GITHUB_TOKEN = $token
    $env:GIT_ASKPASS = $askPassPath
    $env:GIT_TERMINAL_PROMPT = "0"

    Write-Host "Pushing committed source changes..."
    & git @(
        "-c",
        "credential.helper=",
        "push",
        "--set-upstream",
        $Remote,
        $branch
    )
    if ($LASTEXITCODE -ne 0) {
        throw (
            "GitHub refused the push. If this is a fine-grained token, configure Resource owner for the " +
            "repository owner, select $repositoryFullName under Repository access, and grant Repository " +
            "permissions -> Contents: Read and write. For a classic token, grant the repo scope. " +
            "Also authorize organization SSO when the repository requires it."
        )
    }
    Write-Host "Push completed successfully."
}
finally {
    if ($tokenPointer -ne [IntPtr]::Zero) {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($tokenPointer)
    }
    $token = $null
    $secureToken = $null
    $apiHeaders = $null
    $profile = $null
    $repository = $null
    $githubLogin = $null
    $env:DEEPSEEK_WRITER_GITHUB_TOKEN = $previousToken
    $env:GIT_ASKPASS = $previousAskPass
    $env:GIT_TERMINAL_PROMPT = $previousTerminalPrompt
    Remove-Item -LiteralPath $askPassPath -Force -ErrorAction SilentlyContinue
}
