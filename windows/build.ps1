[CmdletBinding()]
param(
    [string]$OutDir = (Join-Path $PSScriptRoot '..\windows-dist'),
    [switch]$SelfTest
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
if ($PSVersionTable.PSEdition -ne 'Desktop') {
    throw 'Use Windows PowerShell 5.1 (powershell.exe) for .NET Framework assembly inspection.'
}
$source = Join-Path $PSScriptRoot 'Cerebra.cs'
$manifest = Join-Path $PSScriptRoot 'app.manifest'
if (!(Test-Path -LiteralPath $source) -or !(Test-Path -LiteralPath $manifest)) { throw 'Missing source or manifest.' }
$ref = Join-Path ${env:ProgramFiles(x86)} 'Reference Assemblies\Microsoft\Framework\.NETFramework\v4.8'
if (!(Test-Path (Join-Path $ref 'mscorlib.dll'))) { throw '.NET Framework 4.8 reference assemblies are not installed.' }
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (!(Test-Path $vswhere)) { throw 'Visual Studio Build Tools with Roslyn are required.' }
$vs = @(& $vswhere -latest -products '*' -requires Microsoft.Component.MSBuild -property installationPath)
if (!$vs -or !$vs[0]) { throw 'Could not locate Visual Studio MSBuild installation.' }
$csc = Join-Path $vs[0] 'MSBuild\Current\Bin\Roslyn\csc.exe'
if (!(Test-Path $csc)) { throw 'Could not locate Roslyn compiler.' }
$compilerVersion = (& $csc -version | Select-Object -First 1).ToString()
$refs = @('mscorlib','System','System.Core','System.Drawing','System.Windows.Forms','System.Net.Http','System.Web.Extensions',
          'System.Security','System.Configuration','System.Runtime.Serialization','System.Xml','Microsoft.CSharp')
foreach($r in $refs) {
    if (!(Test-Path (Join-Path $ref ($r+'.dll')))) { throw "Missing reference: $r" }
}
$buildRoot = Join-Path $env:TEMP ('CerebraWindows-'+[Guid]::NewGuid().ToString('N'))
$null = New-Item -ItemType Directory -Path $buildRoot -Force
$first = New-Item -ItemType Directory -Path (Join-Path $buildRoot 'first') -Force
$second = New-Item -ItemType Directory -Path (Join-Path $buildRoot 'second') -Force
try {
    $framework = Join-Path $buildRoot 'Framework.cs'
    $utf8 = [System.Text.UTF8Encoding]::new($false)
    # Verify production v0.2 has the exact v0.1 credential/history schemas and
    # storage implementation (normalize CRLF for Git checkout differences).
    $sourceText = [IO.File]::ReadAllText($source,[Text.Encoding]::UTF8)
    $sourceText = $sourceText.Replace([string][char]13+[string][char]10,[string][char]10).Replace([string][char]13,[string][char]10)
    $start = $sourceText.IndexOf('    public sealed class Credential',[StringComparison]::Ordinal)
    $end = $sourceText.IndexOf('    sealed class ModelReply',[StringComparison]::Ordinal)
    if ($start -lt 0 -or $end -le $start) { throw 'Could not identify original persistence contract.' }
    $contract = $sourceText.Substring($start,$end-$start)
    $hasher = [Security.Cryptography.SHA256]::Create()
    try { $contractHash = ([BitConverter]::ToString($hasher.ComputeHash($utf8.GetBytes($contract)))).Replace('-','').ToLowerInvariant() }
    finally { $hasher.Dispose() }
    if ($contractHash -ne 'bb9a70571e6a83b46d7891769e4e96b9ed5dd44f7e3f5a07168adf82de5864ca') {
        throw 'Credential and history persistence implementation differs from v0.1; review explicitly.'
    }
    [IO.File]::WriteAllText($framework,'[assembly: System.Runtime.Versioning.TargetFramework(".NETFramework,Version=v4.8", FrameworkDisplayName=".NET Framework 4.8")]', $utf8)
    function Compile-Cerebra([string]$folder) {
        $exe = Join-Path $folder 'Cerebra.exe'
        $args = @('/nologo','/noconfig','/nostdlib+','/target:winexe','/platform:anycpu','/optimize+',
                  '/debug-','/deterministic+','/langversion:5','/codepage:65001','/utf8output',
                  "/win32manifest:$manifest","/out:$exe","/pathmap:$PSScriptRoot=/_/windows,$buildRoot=/_/build")
        $args += @($refs | ForEach-Object { "/reference:$(Join-Path $ref ($_+'.dll'))" })
        $icon = Join-Path $PSScriptRoot 'Cerebra.ico'
        if (Test-Path -LiteralPath $icon) { $args += "/win32icon:$icon" }
        $args += @($source)
        # Some projects declare the framework attribute themselves.
        if ((Get-Content -Raw -LiteralPath $source) -notmatch 'TargetFramework\s*\(') { $args += $framework }
        & $csc @args
        if ($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath $exe)) { throw 'C# compile failed.' }
    }
    Compile-Cerebra $first.FullName
    Compile-Cerebra $second.FullName
    $exe1 = Join-Path $first.FullName 'Cerebra.exe'
    $exe2 = Join-Path $second.FullName 'Cerebra.exe'
    $sha = (Get-FileHash -Algorithm SHA256 $exe1).Hash.ToLowerInvariant()
    $sha2 = (Get-FileHash -Algorithm SHA256 $exe2).Hash.ToLowerInvariant()
    if ($sha -ne $sha2) { throw 'Deterministic rebuild produced different EXE bytes.' }
    $bytes = [IO.File]::ReadAllBytes($exe1)
    if ($bytes.Length -gt 2MB -or $bytes.Length -lt 4096) { throw 'Unexpected portable EXE size.' }
    if ($bytes[0] -ne 0x4D -or $bytes[1] -ne 0x5A) { throw 'Missing MZ header.' }
    $pe = [BitConverter]::ToInt32($bytes,0x3c)
    if ([BitConverter]::ToUInt32($bytes,$pe) -ne 0x4550) { throw 'Missing PE header.' }
    $machine = [BitConverter]::ToUInt16($bytes,$pe+4)
    if ($machine -ne 0x14c) { throw 'Expected managed AnyCPU PE32 assembly.' }
    $subsystem = [BitConverter]::ToUInt16($bytes,$pe+24+68)
    if ($subsystem -ne 2) { throw 'Expected Windows GUI subsystem.' }
    $name = [Reflection.AssemblyName]::GetAssemblyName($exe1)
    if ($name.ProcessorArchitecture.ToString() -ne 'MSIL') { throw 'Unexpected architecture.' }
    $assembly = [Reflection.Assembly]::ReflectionOnlyLoadFrom($exe1)
    $used = @($assembly.GetReferencedAssemblies() | ForEach-Object { $_.Name } | Sort-Object)
    foreach ($r in $used) { if ($r -notin $refs) { throw "Unexpected external dependency: $r" } }
    $sig = (Get-AuthenticodeSignature -FilePath $exe1).Status.ToString()
    if ($sig -ne 'NotSigned') { throw "Unexpected signature status: $sig" }
    $selfTestStatus = 'not-run'
    if ($SelfTest) {
        $p = Start-Process -FilePath $exe1 -ArgumentList '--self-test' -PassThru
        if (!$p.WaitForExit(20000)) {
            Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
            throw 'Self-test failed: timed out.'
        }
        if ($p.ExitCode -ne 0) { throw "Self-test failed: exit $($p.ExitCode)." }
        $selfTestStatus = 'passed'
    }
    $migrationStatus = 'not-run'
    $previewStatus = 'not-run'
    $dist = New-Item -ItemType Directory -Path $OutDir -Force
    if ($SelfTest) {
        # Build a separate CI-only harness against the actual source with
        # ONLY Folder redirected to a unique disposable test directory.
        $oldFolder = 'static readonly string Folder=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"CerebraAI","Windows");'
        $newFolder = 'static readonly string Folder=MigrationTest.TempFolder;'
        if ([regex]::Matches($sourceText,[regex]::Escape($oldFolder)).Count -ne 1) {
            throw 'Cannot isolate migration test safely; refusing profile writes.'
        }
        $testSource = Join-Path $buildRoot 'Cerebra-Migration.cs'
        [IO.File]::WriteAllText($testSource,$sourceText.Replace($oldFolder,$newFolder),$utf8)
        $fixture = Join-Path $PSScriptRoot 'MigrationTest.cs'
        if (!(Test-Path -LiteralPath $fixture)) { throw 'Missing migration harness.' }
        $migrationExe = Join-Path $buildRoot 'MigrationTest.exe'
        $testArgs = @('/nologo','/noconfig','/nostdlib+','/target:exe','/platform:anycpu','/optimize+',
                      '/langversion:5','/codepage:65001','/utf8output','/main:CerebraWindows.MigrationTest',
                      "/out:$migrationExe")
        $testArgs += @($refs | ForEach-Object { "/reference:$(Join-Path $ref ($_+'.dll'))" })
        $testArgs += @($testSource,$fixture)
        if ($sourceText -notmatch 'TargetFramework\s*\(') { $testArgs += $framework }
        & $csc @testArgs
        if ($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath $migrationExe)) { throw 'Migration test compile failed.' }
        $m = Start-Process -FilePath $migrationExe -PassThru -NoNewWindow
        if (!$m.WaitForExit(20000)) {
            Stop-Process -Id $m.Id -Force -ErrorAction SilentlyContinue
            throw 'Migration test timed out.'
        }
        if ($m.ExitCode -ne 0) { throw "Migration test failed: exit $($m.ExitCode)." }
        $migrationStatus = 'v0.1-current-user-dpapi-and-chats-preserved'
        # Optional actual WinForms offscreen preview: no user chats or tokens,
        # no production profile access, never substitute a fabricated image.
        $previewPath = Join-Path $dist.FullName 'preview.png'
        $previewArgs = @('--preview',('"'+$previewPath+'"'))
        try {
            $p = Start-Process -FilePath $migrationExe -ArgumentList $previewArgs -PassThru -NoNewWindow
            if (!$p.WaitForExit(25000)) {
                Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
                throw 'Preview timed out.'
            }
            if ($p.ExitCode -ne 0 -or !(Test-Path -LiteralPath $previewPath)) { throw 'Preview unavailable.' }
            $previewStatus = 'actual-winforms-drawtobitmap-empty-state'
        } catch {
            $previewStatus = 'unavailable-on-runner'
            Remove-Item -LiteralPath $previewPath -Force -ErrorAction SilentlyContinue
            Write-Warning 'Windows offscreen preview could not be captured.'
        }
    }
    $out = Join-Path $dist.FullName 'Cerebra.exe'
    Copy-Item -LiteralPath $exe1 -Destination $out -Force
    if ((Get-FileHash -Algorithm SHA256 $out).Hash.ToLowerInvariant() -ne $sha) { throw 'Copied EXE checksum mismatch.' }
    $hashPath = Join-Path $dist.FullName 'SHA256SUMS.txt'
    [IO.File]::WriteAllText($hashPath,($sha+'  Cerebra.exe'+[Environment]::NewLine),$utf8)
    $info = [ordered]@{
        executable='Cerebra.exe'
        sha256=$sha
        bytes=$bytes.Length
        framework='.NET Framework 4.8'
        architecture='AnyCPU/MSIL'
        subsystem='Windows GUI'
        compiler=$compilerVersion
        deterministicRebuild=$true
        selfTest=$selfTestStatus
        persistenceContractSha256=$contractHash
        migrationTest=$migrationStatus
        preview=$previewStatus
        signature=$sig
        references=$used
    }
    $infoPath = Join-Path $dist.FullName 'build-info.json'
    [IO.File]::WriteAllText($infoPath,($info | ConvertTo-Json -Depth 4),$utf8)
    $readme = Join-Path $PSScriptRoot 'README-Windows.txt'
    if (!(Test-Path -LiteralPath $readme)) { throw 'Missing user instructions.' }
    $zipPath = Join-Path $dist.FullName 'Cerebra-Windows.zip'
    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zipStream = [IO.File]::Open($zipPath,[IO.FileMode]::Create)
    try {
        $archive = [IO.Compression.ZipArchive]::new($zipStream,[IO.Compression.ZipArchiveMode]::Create,$true)
        try {
            foreach($file in @($out,$hashPath,$readme)) {
                $entry = $archive.CreateEntry([IO.Path]::GetFileName($file),[IO.Compression.CompressionLevel]::Optimal)
                $entry.LastWriteTime = [DateTimeOffset]::new(2000,1,1,0,0,0,[TimeSpan]::Zero)
                $srcStream = [IO.File]::OpenRead($file);$targetStream = $entry.Open()
                try { $srcStream.CopyTo($targetStream) } finally { $srcStream.Dispose();$targetStream.Dispose() }
            }
        } finally { $archive.Dispose() }
    } finally { $zipStream.Dispose() }
    $zip = [IO.Compression.ZipFile]::OpenRead($zipPath)
    try {
        $entryStream = $zip.GetEntry('Cerebra.exe').Open()
        $hasher = [Security.Cryptography.SHA256]::Create()
        try {
            $entrySha = ([BitConverter]::ToString($hasher.ComputeHash($entryStream))).Replace('-','').ToLowerInvariant()
            if ($entrySha -ne $sha) { throw 'ZIP content checksum mismatch.' }
        } finally { $hasher.Dispose();$entryStream.Dispose() }
    } finally { $zip.Dispose() }
    Write-Output ($info | ConvertTo-Json -Depth 4)
    Write-Output "Portable artifact: $out"
    Write-Output "Portable archive: $zipPath"
} finally {
    # Only the temporary directory created by this invocation is removed.
    Remove-Item -LiteralPath $buildRoot -Recurse -Force -ErrorAction SilentlyContinue
}
