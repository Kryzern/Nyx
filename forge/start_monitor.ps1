$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
$logs = Join-Path $root 'results\nyx_forge_01'
$local = 'F:\dexter\src\server\.venv\Scripts\python.exe'
$url = 'http://127.0.0.1:8765/'
if (!(Test-Path $local)) { throw 'Set $local to your CUDA PyTorch interpreter.' }
if (!(Get-NetTCPConnection -State Listen -LocalPort 8765 -ErrorAction SilentlyContinue)) {
    New-Item -ItemType Directory -Force -Path $logs | Out-Null
    $flags = @('-B', '-u', "`"$PSScriptRoot\watch.py`"", '--follow', '--python', "`"$local`"")
    $previous = $env:PYTHONPATH
    try {
        if (Get-Command uv -ErrorAction SilentlyContinue) {
            $site = & uv run --no-project --python $local --with playwright python -c 'import pathlib,playwright; print(pathlib.Path(playwright.__file__).parents[1])'
            if ($LASTEXITCODE -eq 0) {
                $env:PYTHONPATH = $site
                $flags += '--sandbox'
            }
        }
        $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
        $proc = Start-Process -FilePath (Get-Command python).Source -ArgumentList $flags -WorkingDirectory $root `
            -WindowStyle Hidden -RedirectStandardOutput "$logs\monitor-$stamp.log" `
            -RedirectStandardError "$logs\monitor-$stamp.err" -PassThru
        Write-Host "Nyx Forge monitor PID $($proc.Id)"
    } finally { $env:PYTHONPATH = $previous }
    Start-Sleep 2
}
$state = Invoke-RestMethod "${url}api/status"
if (!$state.now) { throw 'Another process is using port 8765.' }
Write-Host $url
if (!$args.Contains('--no-browser')) { Start-Process $url }
