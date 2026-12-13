param([switch]$Uninstall, [string[]]$ReplacePaths = @())
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath $PSScriptRoot).ProviderPath
$launcher = Join-Path $root 'mdmath.cmd'
$command = '"' + $launcher + '" "%1"'
$classes = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey('Software\Classes')
$verbs = @('SystemFileAssociations\.md\shell\mdmath', 'Applications\mdmath.cmd\shell\open')
foreach ($verb in $verbs) {
    if ($Uninstall) {
        $existing = $classes.OpenSubKey("$verb\command")
        if ($existing) {
            $owned = $existing.GetValue('') -eq $command
            $existing.Close()
            if ($owned) { $classes.DeleteSubKeyTree($verb, $false) }
        }
    } else {
        $key = $classes.CreateSubKey("$verb\command")
        $key.SetValue('', $command)
        $key.Close()
    }
}
if (!$Uninstall) {
    $key = $classes.OpenSubKey($verbs[0], $true)
    $key.SetValue('', '用 mdmath 打开')
    $key.Close()
}
$classes.Close()

$environmentKey = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey('Environment')
$old = $environmentKey.GetValue('Path', '', [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
$kind = [Microsoft.Win32.RegistryValueKind]::ExpandString
if ($environmentKey.GetValueNames() -contains 'Path') { $kind = $environmentKey.GetValueKind('Path') }
$remove = @($ReplacePaths) + $root
$parts = @($old -split ';' | Where-Object {
    $_ -and $remove -notcontains [Environment]::ExpandEnvironmentVariables($_.Trim().Trim('"')).TrimEnd('\')
})
if (!$Uninstall) { $parts += $root }
$environmentKey.SetValue('Path', ($parts -join ';'), $kind)
$environmentKey.Close()
Add-Type -Namespace Mdmath -Name Shell -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("user32.dll", CharSet = System.Runtime.InteropServices.CharSet.Unicode)]
public static extern System.IntPtr SendMessageTimeout(System.IntPtr hwnd, uint msg, System.IntPtr wparam, string value, uint flags, uint timeout, out System.IntPtr result);
'@
$result = [IntPtr]::Zero
[void][Mdmath.Shell]::SendMessageTimeout([IntPtr]65535, 26, [IntPtr]::Zero, 'Environment', 2, 1500, [ref]$result)
if ($Uninstall) { Write-Host '已移除当前目录的命令和菜单注册。' } else { Write-Host "mdmath 已注册到 $root" }
