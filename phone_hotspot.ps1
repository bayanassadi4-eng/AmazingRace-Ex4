# Turns on the laptop's Mobile hotspot while the laptop is on the car's Wi-Fi.
# The Windows Settings page refuses this when there is no internet.
#
#   powershell -ExecutionPolicy Bypass -File phone_hotspot.ps1          on
#   powershell -ExecutionPolicy Bypass -File phone_hotspot.ps1 off      off
param([string]$Action = 'on')
$ErrorActionPreference = 'Stop'

try {
    Add-Type -AssemblyName System.Runtime.WindowsRuntime
    $null = [Windows.Networking.Connectivity.NetworkInformation, Windows.Networking.Connectivity, ContentType = WindowsRuntime]
    $null = [Windows.Networking.NetworkOperators.NetworkOperatorTetheringManager, Windows.Networking.NetworkOperators, ContentType = WindowsRuntime]
    $resultType = [Windows.Networking.NetworkOperators.NetworkOperatorTetheringOperationResult]

    # Waits for a Windows operation to finish.
    $asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
        $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
        $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
    function Wait-Result($operation) {
        $task = $asTask.MakeGenericMethod($resultType).Invoke($null, @($operation))
        if (-not $task.Wait(20000)) { throw 'Windows did not answer in 20 seconds.' }
        $task.Result
    }

    $network = [Windows.Networking.Connectivity.NetworkInformation]::GetConnectionProfiles() |
        Where-Object { "$($_.GetNetworkConnectivityLevel())" -ne 'None' } |
        Sort-Object { $_.ProfileName -notlike 'WL_FPV_CAR*' } | Select-Object -First 1
    if ($null -eq $network) { throw "The laptop is not on any Wi-Fi. Connect it to the car's Wi-Fi first." }
    Write-Host "Laptop network: $($network.ProfileName)"

    $manager = [Windows.Networking.NetworkOperators.NetworkOperatorTetheringManager]::CreateFromConnectionProfile($network)
    if ($Action -eq 'off') {
        $result = Wait-Result ($manager.StopTetheringAsync())
        Write-Host "Hotspot off: $($result.Status)"
        exit
    }
    if ("$($manager.TetheringOperationalState)" -ne 'On') {
        $result = Wait-Result ($manager.StartTetheringAsync())
        if ("$($result.Status)" -ne 'Success') { throw "$($result.Status) $($result.AdditionalErrorMessage)" }
    }
    $hotspot = $manager.GetCurrentAccessPointConfiguration()
    Write-Host ''
    Write-Host 'HOTSPOT IS ON. Connect the phone to:'
    Write-Host "  Wi-Fi name: $($hotspot.Ssid)"
    Write-Host "  Password:   $($hotspot.Passphrase)"
} catch {
    Write-Host "HOTSPOT DID NOT START: $($_.Exception.Message)"
    exit 1
}
