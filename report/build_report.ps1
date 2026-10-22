$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$latexmkCmd = Get-Command latexmk -ErrorAction SilentlyContinue
if ($latexmkCmd) {
    & latexmk -xelatex -interaction=nonstopmode -halt-on-error -file-line-error main.tex
    if ($LASTEXITCODE -ne 0) { throw 'LaTeX compilation failed; inspect main.log.' }
} else {
    if (-not (Get-Command xelatex -ErrorAction SilentlyContinue)) { throw 'XeLaTeX is not installed. On Overleaf choose XeLaTeX and Recompile from scratch.' }
    for ($pass = 1; $pass -le 3; $pass++) {
        & xelatex -interaction=nonstopmode -halt-on-error -file-line-error main.tex
        if ($LASTEXITCODE -ne 0) { throw "XeLaTeX failed on pass $pass; inspect main.log." }
    }
}
if (-not (Test-Path -LiteralPath 'main.toc')) { throw 'Table of contents file missing.' }
if (-not (Select-String -LiteralPath 'main.toc' -Pattern 'contentsline')) { throw 'Table of contents is empty.' }
if (Select-String -LiteralPath 'main.log' -Pattern 'There were undefined references|Citation .* undefined|There were undefined citations') { throw 'Unresolved references or citations; inspect main.log.' }
if (-not (Test-Path -LiteralPath 'main.pdf')) { throw 'PDF missing.' }
Write-Output 'PDF generated; review all pages before release.'
