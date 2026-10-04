param(
    [switch]$All,
    [string]$PlotsPath
)

# Support both -All and --all / -all syntax
if ($All -or ($args -contains "--all") -or ($args -contains "-all")) {
    $All = $true
}

if (-not $PlotsPath) {
    $PlotsPath = Join-Path (Split-Path -Parent $PSScriptRoot) "plots"
}

if (-not (Test-Path -LiteralPath $PlotsPath)) {
    Write-Host "Plots directory not found at: $PlotsPath"
    exit 0
}

$subdirs = Get-ChildItem -LiteralPath $PlotsPath -Directory | Sort-Object LastWriteTime -Descending

if (-not $subdirs -or $subdirs.Count -eq 0) {
    Write-Host "No subdirectories found in: $PlotsPath"
    exit 0
}

if ($All) {
    Write-Host "Flag --all specified. Clearing all $($subdirs.Count) plot directories..."
    $toDelete = $subdirs
} else {
    $latest = $subdirs[0]
    $toDelete = $subdirs | Select-Object -Skip 1
    Write-Host "Keeping latest directory: $($latest.Name)"

    if (-not $toDelete -or $toDelete.Count -eq 0) {
        Write-Host "Only 1 plot directory present. Nothing to delete."
        exit 0
    }
}

foreach ($dir in $toDelete) {
    Write-Host "Deleting: $($dir.Name)"
    Remove-Item -LiteralPath $dir.FullName -Recurse -Force
}

Write-Host "Cleanup completed successfully."
