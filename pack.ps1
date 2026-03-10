# Medical QA System - Package Script
$ErrorActionPreference = "Stop"

$sourceDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$tempDir = Join-Path $env:TEMP "medical_qa_deploy_temp"
$zipPath = Join-Path $sourceDir "..\medical_qa_deploy.zip"

Write-Host "Packing Medical QA System..."

# Clean temp directory
if (Test-Path $tempDir) { Remove-Item -Recurse -Force $tempDir }
New-Item -ItemType Directory -Path $tempDir | Out-Null

# Copy files excluding unwanted items
Get-ChildItem -Path $sourceDir -Recurse | Where-Object {
    $path = $_.FullName
    $relPath = $path.Substring($sourceDir.Length)

    # Exclude patterns
    if ($relPath -match '__pycache__') { return $false }
    if ($relPath -match '\\.pyc$') { return $false }
    if ($relPath -match '\\.git\\') { return $false }
    if ($relPath -match '\\.env$') { return $false }
    if ($relPath -match '\\logs\\') { return $false }
    if ($relPath -match '\\.log$') { return $false }
    if ($relPath -match 'medicine_data') { return $false }
    if ($relPath -match '\\.venv') { return $false }
    if ($relPath -match '\\venv\\') { return $false }
    if ($relPath -match '\\.idea') { return $false }
    if ($relPath -match '\\.vscode') { return $false }
    if ($relPath -match 'egg-info') { return $false }
    if ($relPath -match '\\.cache') { return $false }
    if ($relPath -match '\\.claude') { return $false }
    if ($relPath -match '\\.jsonl$') { return $false }

    # Exclude model files but keep .gitkeep and config.json
    if ($relPath -match 'models\\[^\\]+$') {
        if ($_.Name -ne '.gitkeep' -and $_.Name -ne 'config.json') {
            return $false
        }
    }

    return $true
} | ForEach-Object {
    $destPath = $_.FullName.Replace($sourceDir, $tempDir)
    if ($_.PSIsContainer) {
        New-Item -ItemType Directory -Path $destPath -Force | Out-Null
    } else {
        $destDir = Split-Path -Parent $destPath
        if (!(Test-Path $destDir)) {
            New-Item -ItemType Directory -Path $destDir -Force | Out-Null
        }
        Copy-Item -Path $_.FullName -Destination $destPath -Force
    }
}

# Create zip
if (Test-Path $zipPath) { Remove-Item $zipPath -Force }
Compress-Archive -Path "$tempDir\*" -DestinationPath $zipPath -CompressionLevel Optimal

# Cleanup
Remove-Item -Recurse -Force $tempDir

# Result
$zipFile = Get-Item $zipPath
$sizeMB = [math]::Round($zipFile.Length / 1MB, 2)

Write-Host ""
Write-Host "Package created successfully!"
Write-Host "Location: $zipPath"
Write-Host "Size: $sizeMB MB"