param(
    [string]$RepositoryName = "mini-sglang-step-by-step",
    [string[]]$Owners = @("pitmates", "a2-teamwork")
)

$ErrorActionPreference = "Stop"

function Invoke-Git {
    param([string[]]$Arguments)
    & git @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "git $($Arguments -join ' ') failed with exit code $LASTEXITCODE"
    }
}

if (-not (Test-Path ".git")) {
    throw "Run this script from the mini-sglang-step-by-step repository root."
}

$status = @(git status --porcelain)
if ($status.Count -gt 0) {
    throw "Working tree is not clean. Commit or stash changes before pushing."
}

$branches = @(git for-each-ref "refs/heads" "--format=%(refname:short)")
foreach ($requiredBranch in @("main", "develop")) {
    if ($branches -notcontains $requiredBranch) {
        throw "Local branch '$requiredBranch' does not exist."
    }
}

$tags = @(git tag --sort=v:refname)
if ($tags.Count -eq 0) {
    throw "No local version tags were found."
}

foreach ($owner in $Owners) {
    $remoteName = $owner
    $remoteUrl = "https://github.com/$owner/$RepositoryName.git"
    $existingUrl = (& git remote get-url $remoteName 2>$null)
    if ($LASTEXITCODE -eq 0) {
        if ($existingUrl -ne $remoteUrl) {
            Invoke-Git @("remote", "set-url", $remoteName, $remoteUrl)
        }
    } else {
        Invoke-Git @("remote", "add", $remoteName, $remoteUrl)
    }

    Write-Host "Pushing main, develop and tags to $remoteUrl" -ForegroundColor Cyan
    Invoke-Git @("push", "--set-upstream", $remoteName, "main")
    Invoke-Git @("push", "--set-upstream", $remoteName, "develop")
    Invoke-Git @("push", $remoteName, "--tags")
}

Write-Host "Push completed for all configured GitHub repositories." -ForegroundColor Green
