$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python)) {
    $python = Join-Path $HOME 'Downloads\InferenceX\.venv-gpu\Scripts\python.exe'
}
if (!(Test-Path -LiteralPath $python)) {
    throw 'Create a project CUDA-enabled PyTorch environment first; see README.md.'
}
& $python src/server.py
