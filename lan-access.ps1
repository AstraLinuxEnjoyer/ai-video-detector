param([switch]$ConfigureFirewall, [int]$FirewallPort = 8787,
      [string]$FirewallAddress, [string]$FirewallSubnet)

function Get-TraceSubnet {
    param([string]$Address, [string]$Mask)
    $ip = [System.Net.IPAddress]::Parse($Address).GetAddressBytes()
    $bits = [System.Net.IPAddress]::Parse($Mask).GetAddressBytes()
    if ($ip.Length -ne 4 -or $bits.Length -ne 4) { throw 'IPv4 is required.' }
    $network = @(); $prefix = 0; $zeroSeen = $false
    for ($i=0; $i -lt 4; $i++) {
        $network += ($ip[$i] -band $bits[$i])
        for ($bit=7; $bit -ge 0; $bit--) {
            if (($bits[$i] -band (1 -shl $bit)) -ne 0) {
                if ($zeroSeen) { throw 'Invalid subnet mask.' }
                $prefix++
            } else { $zeroSeen = $true }
        }
    }
    return ($network -join '.') + '/' + $prefix
}

function Test-TracePrivateIPv4 {
    param([string]$Address)
    $parsed = $null
    if (-not [System.Net.IPAddress]::TryParse($Address, [ref]$parsed)) { return $false }
    $bytes = $parsed.GetAddressBytes()
    return $bytes.Length -eq 4 -and ($bytes[0] -eq 10 -or
        ($bytes[0] -eq 172 -and $bytes[1] -ge 16 -and $bytes[1] -le 31) -or
        ($bytes[0] -eq 192 -and $bytes[1] -eq 168))
}

function Get-TraceLanConfiguration {
    param([string]$PreferredAddress)
    $found = @()
    foreach ($adapter in [System.Net.NetworkInformation.NetworkInterface]::GetAllNetworkInterfaces()) {
        if ($adapter.OperationalStatus -ne 'Up' -or $adapter.NetworkInterfaceType -in @('Loopback','Tunnel')) { continue }
        $properties = $adapter.GetIPProperties()
        $gateway = @($properties.GatewayAddresses | Where-Object { $_.Address.AddressFamily -eq 'InterNetwork' -and $_.Address.ToString() -ne '0.0.0.0' }).Count -gt 0
        foreach ($unicast in $properties.UnicastAddresses) {
            $address = $unicast.Address.ToString()
            if (-not (Test-TracePrivateIPv4 $address)) { continue }
            $found += [PSCustomObject]@{ Address=$address; Subnet=(Get-TraceSubnet $address $unicast.IPv4Mask.ToString()); Interface=$adapter.Name; Gateway=$gateway }
        }
    }
    if ($PreferredAddress) { $found = @($found | Where-Object { $_.Address -eq $PreferredAddress }) }
    $selected = $found | Sort-Object @{Expression='Gateway';Descending=$true},Address | Select-Object -First 1
    if (-not $selected) { throw 'Private IPv4 network not found. Connect to Wi-Fi/Ethernet or use -LanAddress with this computer''s private IPv4 address.' }
    return $selected
}

function Test-TraceLanFirewall {
    param([int]$Port, [string]$Address, [string]$Subnet)
    try {
        $rule = Get-NetFirewallRule -Name "DigitalTrace-LAN-TCP-$Port" -ErrorAction Stop
        $ports = $rule | Get-NetFirewallPortFilter -ErrorAction Stop
        $addresses = $rule | Get-NetFirewallAddressFilter -ErrorAction Stop
        return $rule.Group -eq 'DigitalTrace LAN' -and $rule.Enabled -eq 'True' -and
            $rule.Direction -eq 'Inbound' -and $rule.Action -eq 'Allow' -and
            [string]$rule.Profile -eq 'Private' -and $rule.EdgeTraversalPolicy -eq 'Block' -and
            [string]$ports.Protocol -eq 'TCP' -and [string]$ports.LocalPort -eq [string]$Port -and
            [string]$addresses.LocalAddress -eq $Address -and [string]$addresses.RemoteAddress -eq $Subnet
    } catch { return $false }
}

function Set-TraceLanFirewall {
    param([int]$Port, [string]$Address, [string]$Subnet)
    if ($Port -lt 1024 -or $Port -gt 65535 -or -not (Test-TracePrivateIPv4 $Address)) { throw 'Invalid LAN firewall arguments.' }
    $parts = $Subnet.Split('/')
    if ($parts.Length -ne 2 -or -not (Test-TracePrivateIPv4 $parts[0])) { throw 'A private IPv4 subnet is required.' }
    $prefix = 0
    if (-not [int]::TryParse($parts[1], [ref]$prefix) -or $prefix -lt 8 -or $prefix -gt 32) { throw 'Invalid prefix length.' }
    $mask = @()
    for ($i=0; $i -lt 4; $i++) { $count=[Math]::Min(8,[Math]::Max(0,$prefix-$i*8)); $mask += (256 - [int][Math]::Pow(2,8-$count)) }
    if ((Get-TraceSubnet $Address ($mask -join '.')) -ne $Subnet) { throw 'Address/subnet mismatch.' }
    $bytes=[System.Net.IPAddress]::Parse($Address).GetAddressBytes()
    if (($bytes[0] -eq 172 -and $prefix -lt 12) -or ($bytes[0] -eq 192 -and $prefix -lt 16)) { throw 'Subnet must stay within RFC1918.' }
    $name = "DigitalTrace-LAN-TCP-$Port"
    $existing = Get-NetFirewallRule -Name $name -ErrorAction SilentlyContinue
    if ($existing) {
        if ($existing.Group -ne 'DigitalTrace LAN') { throw 'A firewall rule with this name belongs to another configuration.' }
        $existing | Remove-NetFirewallRule -ErrorAction Stop
    }
    New-NetFirewallRule -Name $name -DisplayName "DigitalTrace LAN TCP $Port" -Group 'DigitalTrace LAN' `
        -Direction Inbound -Action Allow -Enabled True -Protocol TCP -LocalPort $Port `
        -LocalAddress $Address -RemoteAddress $Subnet -Profile Private -EdgeTraversalPolicy Block -ErrorAction Stop | Out-Null
}

function Enable-TraceLanFirewall {
    param([int]$Port, [string]$Address, [string]$Subnet)
    if (Test-TraceLanFirewall $Port $Address $Subnet) { return }
    Write-Host 'Windows will ask permission to allow this port only on the private local network.'
    $arguments = '-NoProfile -ExecutionPolicy Bypass -File "' + (Join-Path $PSScriptRoot 'lan-access.ps1') +
        '" -ConfigureFirewall -FirewallPort ' + $Port + ' -FirewallAddress ' + $Address + ' -FirewallSubnet ' + $Subnet
    try {
        $process = Start-Process powershell.exe -Verb RunAs -ArgumentList $arguments -WindowStyle Hidden -PassThru -Wait -ErrorAction Stop
        if ($process.ExitCode -ne 0) { throw 'Firewall helper failed.' }
    } catch { throw 'Could not allow LAN access in Windows Firewall. Run start-lan.cmd again and approve the Windows prompt. Only a Private network profile is supported.' }
    if (-not (Test-TraceLanFirewall $Port $Address $Subnet)) { throw 'The LAN firewall rule could not be verified. Check Windows Firewall policy.' }
}

if ($ConfigureFirewall) {
    $ErrorActionPreference = 'Stop'
    try { Set-TraceLanFirewall $FirewallPort $FirewallAddress $FirewallSubnet; exit 0 }
    catch { Write-Error $_; exit 1 }
}
