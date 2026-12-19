# WildGuard Firewall Fix — Run this as Administrator
# Right-click PowerShell → "Run as administrator" → paste the path to this script

Write-Host "`n=== WildGuard Firewall Fix ===" -ForegroundColor Cyan

# Remove old narrowly-scoped rules
Write-Host "Removing old rules..." -ForegroundColor Yellow
netsh advfirewall firewall delete rule name="WildGuard Flask TCP 5000 Public" 2>$null
netsh advfirewall firewall delete rule name="WildGuard Flask TCP 5000" 2>$null

# Add one rule that works on ALL profiles (Private, Public, Domain)
Write-Host "Adding unified rule for port 5000 (all profiles)..." -ForegroundColor Yellow
netsh advfirewall firewall add rule `
    name="WildGuard Flask TCP 5000" `
    dir=in `
    action=allow `
    protocol=TCP `
    localport=5000 `
    profile=any `
    description="Allow ESP32-CAM to reach Flask server on port 5000"

# Verify
Write-Host "`n=== Verification ===" -ForegroundColor Cyan
netsh advfirewall firewall show rule name="WildGuard Flask TCP 5000" verbose

Write-Host "`nFirewall fix complete!" -ForegroundColor Green
Write-Host "Press any key to close..."
$null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")
