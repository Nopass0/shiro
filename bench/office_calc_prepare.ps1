# Only for the disposable Windows runner. Never invoke msiexec or register services.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
if ($env:RUNNER_OS -ne 'Windows' -or $env:GITHUB_ACTIONS -ne 'true' -or -not $env:RUNNER_TEMP) {
    throw 'Use the dedicated manual Windows job.'
}
$work = Join-Path $env:RUNNER_TEMP 'shiro-libreoffice'
$headers = Join-Path $work 'include'
New-Item -ItemType Directory -Path $work | Out-Null
New-Item -ItemType Directory -Path $headers | Out-Null

function Receive-CalcFile([string]$Url, [string]$File, [string]$Sha256) {
    $options = @(
        '--silent', '--show-error', '--fail', '--location', '--retry', '2',
        '--proto', '=https', '--proto-redir', '=https', '--connect-timeout', '30',
        '--max-time', '420', '--max-filesize', '376360960',
        '--output', $File, $Url
    )
    & "$env:SystemRoot\System32\curl.exe" @options
    if ($LASTEXITCODE -ne 0) { throw "Failed to retrieve $Url" }
    $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $File).Hash
    if ($hash -ne $Sha256) { throw "Digest mismatch for $Url" }
}
$tag = 'libreoffice-26.8.4.1'
$checks = @{
    'LibreOfficeKit.h' = 'b64561b8b1a19c7d06d91d52c821c68cf2fcbf0206d1cf0b742b4b0889c8cae4'
    'LibreOfficeKitTypes.h' = '62534a5f692c327b0be1b6c0331ca160347e815f6f702cf3faf6a5cea44d6464'
    'LibreOfficeKitEnums.h' = 'a3847b35aa4c10fa40324f7e941200868854418b039cef4a81b53c457a5f0a52'
    'LibreOfficeKitInit.h' = '8c31a6d734081d7e55ce9b7de25bf65474b6e348c1f378331c68cde6c90067a2'
}
foreach ($name in $checks.Keys) {
    $url = "https://raw.githubusercontent.com/LibreOffice/core/$tag/include/LibreOfficeKit/$name"
    Receive-CalcFile $url (Join-Path $headers $name) $checks[$name]
}
$msi = Join-Path $work 'LibreOffice_26.8.4_Win_x86-64.msi'
$url = 'https://download.documentfoundation.org/libreoffice/stable/26.8.4/win/x86_64/LibreOffice_26.8.4_Win_x86-64.msi'
# SHA-256 published by The Document Foundation at the URL above with .mirrorlist appended.
Receive-CalcFile $url $msi 'ee44cbdb322e78eb730ccc4f6a3363443f71918b8ac7970dd3297a44da4588db'
$sign = Get-AuthenticodeSignature -LiteralPath $msi
if ($sign.Status -ne 'Valid') { throw "Invalid installer signature: $($sign.Status)" }
$subject = $sign.SignerCertificate.GetNameInfo([System.Security.Cryptography.X509Certificates.X509NameType]::SimpleName, $false)
$fingerprint = $sign.SignerCertificate.GetCertHashString([System.Security.Cryptography.HashAlgorithmName]::SHA256)
if ($subject -ne 'The Document Foundation' -or $fingerprint -ne '56a0f24a43f0a2bfa477070cafd708f916851ae123f5c17345bda100ecbc8391') {
    throw 'Unexpected signing certificate.'
}
Write-Host "Verified $subject and pinned LibreOffice 26.8.4 package."
$unpacked = Join-Path $work 'unpacked'
python -B -u -m bench.office_calc_msi $msi $unpacked
if ($LASTEXITCODE -ne 0) { throw 'Unable to extract the validated package.' }
$program = Join-Path $unpacked 'office\program'
"CALC_PROGRAM=$program" >> $env:GITHUB_ENV
"CALC_HEADERS=$headers" >> $env:GITHUB_ENV
