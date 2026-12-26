param([string]$ConfigPath = '', [string]$DataPath = '', [int]$Port = 8768)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$localPath = Join-Path $PSScriptRoot 'launch.local.json'
if (Test-Path -LiteralPath $localPath) {
    $local = Get-Content -LiteralPath $localPath -Raw -Encoding UTF8 | ConvertFrom-Json
    if (-not $ConfigPath -and $local.config) { $ConfigPath = [IO.Path]::Combine($repoRoot, $local.config) }
    if (-not $DataPath -and $local.data) { $DataPath = [IO.Path]::Combine($repoRoot, $local.data) }
    if (-not $PSBoundParameters.ContainsKey('Port') -and $null -ne $local.port) { $Port = [int]$local.port }
}
if ($Port -lt 1 -or $Port -gt 65535) { throw 'Invalid Studio launcher port' }
if (-not $ConfigPath) { $ConfigPath = Join-Path $PSScriptRoot 'config.local.json' }
if (-not $DataPath) { $DataPath = Join-Path $repoRoot 'studio_data' }
if (-not (Test-Path -LiteralPath $ConfigPath)) { Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'config.example.json') -Destination $ConfigPath }
$config = Get-Content -LiteralPath $ConfigPath -Raw | ConvertFrom-Json
$pythonPath = Join-Path $repoRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { $pythonPath = $config.llm_python }
if (-not $pythonPath) { $pythonPath = (Get-Command python.exe).Source }
if (-not (Test-Path -LiteralPath $pythonPath)) { throw 'The configured Python executable does not exist.' }
Push-Location -LiteralPath $repoRoot
try {
    & $pythonPath -B -m studio.startup --config $ConfigPath --data $DataPath --port $Port --start-comfy --open
    if ($LASTEXITCODE -ne 0) { throw 'Studio could not start. Check studio_data/logs/studio.log.' }
}
finally { Pop-Location }
