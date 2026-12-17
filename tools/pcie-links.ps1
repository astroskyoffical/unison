# List every PCI device with its PCIe link (current / max speed and width)
# and its location path, so slot wiring and lane sharing can be read.
$speedName = @{ 1 = "Gen1"; 2 = "Gen2"; 3 = "Gen3"; 4 = "Gen4"; 5 = "Gen5"; 6 = "Gen6" }
$keys = "DEVPKEY_PciDevice_CurrentLinkSpeed", "DEVPKEY_PciDevice_CurrentLinkWidth",
        "DEVPKEY_PciDevice_MaxLinkSpeed", "DEVPKEY_PciDevice_MaxLinkWidth",
        "DEVPKEY_Device_LocationInfo", "DEVPKEY_Device_LocationPaths"
Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -like "PCI\*" } | ForEach-Object {
    $props = Get-PnpDeviceProperty -InstanceId $_.InstanceId -KeyName $keys -ErrorAction SilentlyContinue
    $v = @{}; foreach ($p in $props) { $v[$p.KeyName] = $p.Data }
    $cw = $v["DEVPKEY_PciDevice_CurrentLinkWidth"]
    if (-not $cw) { return }
    [pscustomobject]@{
        Name     = $_.FriendlyName
        Now      = "$($speedName[[int]$v['DEVPKEY_PciDevice_CurrentLinkSpeed']]) x$cw"
        Max      = "$($speedName[[int]$v['DEVPKEY_PciDevice_MaxLinkSpeed']]) x$($v['DEVPKEY_PciDevice_MaxLinkWidth'])"
        Location = $v["DEVPKEY_Device_LocationInfo"]
        Path     = ($v["DEVPKEY_Device_LocationPaths"] | Select-Object -First 1)
    }
} | Sort-Object Path | Format-Table -AutoSize -Wrap
