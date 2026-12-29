using BaslerCameraHub.Cameras;

namespace BaslerCameraHub.Monitoring;

public sealed class CameraHealth
{
    public required string Id { get; init; }
    public required string Name { get; init; }
    public string DeviceUserId { get; init; } = "";
    public bool Connected { get; init; }
    public string SerialNumber { get; init; } = "";
    public string IpAddress { get; init; } = "";
    public long FrameCounter { get; init; }
    public long TriggerCounter { get; init; }
    public long IncompleteFrames { get; init; }
    public DateTimeOffset? LastCapture { get; init; }
    public string? Error { get; init; }
}

public sealed class CameraHealthMonitor
{
    private readonly IReadOnlyList<ICameraDevice> _cameras;
    private readonly IReadOnlyDictionary<string, CameraSettings> _settings;

    public CameraHealthMonitor(IReadOnlyList<ICameraDevice> cameras, IReadOnlyList<CameraSettings> settings)
    {
        _cameras = cameras;
        _settings = settings.ToDictionary(item => item.Id);
    }

    public IReadOnlyList<CameraHealth> Snapshot()
    {
        return _cameras.Select(camera =>
        {
            _settings.TryGetValue(camera.Id, out var settings);
            return new CameraHealth
            {
                Id = camera.Id,
                Name = settings?.Name ?? camera.Id,
                DeviceUserId = settings?.DeviceUserId ?? "",
                Connected = camera.IsConnected,
                SerialNumber = string.IsNullOrWhiteSpace(camera.SerialNumber) ? settings?.SerialNumber ?? "" : camera.SerialNumber,
                IpAddress = string.IsNullOrWhiteSpace(camera.IpAddress) ? settings?.IpAddress ?? "" : camera.IpAddress,
                FrameCounter = camera.FrameCounter,
                TriggerCounter = camera.TriggerCounter,
                IncompleteFrames = camera.IncompleteFrames,
                LastCapture = camera.LastCapture,
                Error = camera.LastError,
            };
        }).ToList();
    }

    public async Task ReconnectAsync(CancellationToken cancellationToken)
    {
        foreach (var camera in _cameras.Where(item => !item.IsConnected))
        {
            try
            {
                await camera.ConnectAsync(cancellationToken);
            }
            catch (Exception)
            {
                // The camera records its own last error. Acquisition does not continue as healthy.
            }
        }
    }
}
