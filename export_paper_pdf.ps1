param([Parameter(Mandatory=$true)][string]$InputDocx, [Parameter(Mandatory=$true)][string]$OutputPdf)
$ErrorActionPreference = 'Stop'
$source = (Resolve-Path -LiteralPath $InputDocx).Path
$destination = [System.IO.Path]::GetFullPath($OutputPdf)
$workspace = [System.IO.Path]::GetFullPath('C:\Users\mitra\Documents\NitCon Project\')
if (-not $destination.StartsWith($workspace, [System.StringComparison]::OrdinalIgnoreCase)) { throw 'PDF destination must be inside project' }
[System.IO.Directory]::CreateDirectory([System.IO.Path]::GetDirectoryName($destination)) | Out-Null
$word = $null
$document = $null
try {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $word.AutomationSecurity = 3
    $document = $word.Documents.Open($source, $false, $true, $false)
    $document.ExportAsFixedFormat($destination, 17)
    Write-Output "Read-only PDF export complete: $destination"
} finally {
    if ($null -ne $document) { $document.Close(0) }
    if ($null -ne $word) { $word.Quit() }
}
