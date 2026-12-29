namespace BaslerCameraHub.Cameras;

public sealed class CameraBinding
{
    public required CameraSettings Settings { get; init; }
    public DiscoveredCamera? Device { get; init; }
    public required string State { get; init; }
    public string Detail { get; init; } = "";
}

public sealed class CameraManager
{
    public IReadOnlyList<CameraBinding> Bind(IReadOnlyList<CameraSettings> configured, IReadOnlyList<DiscoveredCamera> discovered)
    {
        var used = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var bindings = new List<CameraBinding>();
        foreach (var camera in configured)
        {
            if (!camera.Enabled)
            {
                bindings.Add(new CameraBinding { Settings = camera, State = "disabled", Detail = $"{camera.Id} is disabled." });
                continue;
            }
            DiscoveredCamera? match = null;
            if (!string.IsNullOrWhiteSpace(camera.SerialNumber))
            {
                match = discovered.FirstOrDefault(item =>
                    string.Equals(item.SerialNumber, camera.SerialNumber, StringComparison.OrdinalIgnoreCase)
                    && used.Add(item.SerialNumber));
            }
            else if (!string.IsNullOrWhiteSpace(camera.DeviceUserId))
            {
                match = discovered.FirstOrDefault(item =>
                    string.Equals(item.DeviceUserId, camera.DeviceUserId, StringComparison.OrdinalIgnoreCase)
                    && used.Add(item.SerialNumber.Length > 0 ? item.SerialNumber : item.DeviceUserId));
            }
            if (match == null)
            {
                bindings.Add(new CameraBinding
                {
                    Settings = camera,
                    State = "missing",
                    Detail = $"No discovered camera matches {camera.Id} serial '{camera.SerialNumber}' or DeviceUserID '{camera.DeviceUserId}'.",
                });
                continue;
            }
            if (!string.IsNullOrWhiteSpace(camera.DeviceUserId)
                && !string.IsNullOrWhiteSpace(match.DeviceUserId)
                && !string.Equals(match.DeviceUserId, camera.DeviceUserId, StringComparison.Ordinal))
            {
                bindings.Add(new CameraBinding
                {
                    Settings = camera,
                    Device = match,
                    State = "mismatch",
                    Detail = $"{camera.Id} serial {match.SerialNumber} has DeviceUserID '{match.DeviceUserId}'.",
                });
                continue;
            }
            bindings.Add(new CameraBinding { Settings = camera, Device = match, State = "bound", Detail = match.SerialNumber });
        }
        return bindings;
    }
}
