# T0 gate — must pass before any merge to main. Exit 0 = green.
$repo = Split-Path $PSScriptRoot -Parent
& "$repo\.venv\Scripts\python.exe" -m pytest "$repo\tests" -q
exit $LASTEXITCODE
