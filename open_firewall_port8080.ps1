# Run this script AS ADMINISTRATOR to open ports 8080 and 8443 for the ISL Translator
# Right-click this file -> "Run with PowerShell" as Administrator

$rules = @(
    @{ Name = "ISL Translator Port 8080 (HTTP)";  Port = 8080 },
    @{ Name = "ISL Translator Port 8443 (HTTPS)"; Port = 8443 }
)

foreach ($r in $rules) {
    Remove-NetFirewallRule -DisplayName $r.Name -ErrorAction SilentlyContinue
    New-NetFirewallRule `
        -DisplayName $r.Name `
        -Direction   Inbound `
        -Protocol    TCP `
        -LocalPort   $r.Port `
        -Action      Allow `
        -Profile     Any | Out-Null
    Write-Host "OK  Firewall rule added: $($r.Name)" -ForegroundColor Green
}

$ip = (Get-NetIPAddress -AddressFamily IPv4 |
       Where-Object { $_.InterfaceAlias -like "*Wi-Fi*" -or $_.InterfaceAlias -like "*Wireless*" } |
       Select-Object -First 1).IPAddress

Write-Host ""
Write-Host "Your local IP  : $ip" -ForegroundColor Cyan
Write-Host "iOS app URL    : https://${ip}:8443" -ForegroundColor Cyan
Write-Host "iOS cert URL   : https://${ip}:8443/cert" -ForegroundColor Cyan
Write-Host ""
Write-Host "Press any key to exit..."
$null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")
