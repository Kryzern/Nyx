# Inside Windows Sandbox: fetch python.org's signed embeddable Python 3.12 (unsigned builds are
# blocked by the sandbox image's code-integrity policy since 2026-12-17) and point it at the venv.
$ErrorActionPreference = "Stop"
$dir = "C:\py"
$repo = (Resolve-Path "$PSScriptRoot\..\..").Path
if (-not (Test-Path "$dir\python.exe")) {
  New-Item -ItemType Directory -Force $dir | Out-Null
  $zip = "$env:TEMP\py.zip"
  Invoke-WebRequest "https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip" -OutFile $zip -UseBasicParsing
  Expand-Archive $zip $dir -Force
}
Set-Content "$dir\python312._pth" "python312.zip`r`n.`r`n$repo`r`nimport site" -Encoding ascii
Copy-Item "$PSScriptRoot\pyboot\sitecustomize.py" "$dir\sitecustomize.py" -Force
(Get-AuthenticodeSignature "$dir\python.exe").Status
