param([string]$ConfigPath = '', [string]$DataPath = '', [int]$Port = 8767)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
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
