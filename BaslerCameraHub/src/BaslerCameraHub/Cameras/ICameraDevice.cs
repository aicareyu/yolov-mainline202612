namespace BaslerCameraHub.Cameras;

public interface ICameraDevice
{
    string Id { get; }
    string SerialNumber { get; }
    string IpAddress { get; }
    bool IsConnected { get; }
    long FrameCounter { get; }
    long TriggerCounter { get; }
    long IncompleteFrames { get; }
    string? LastError { get; }
    DateTimeOffset? LastCapture { get; }
    Task ConnectAsync(CancellationToken cancellationToken);
    Task DisconnectAsync();
    Task<CapturedFrame?> GrabOneAsync(TimeSpan timeout, CancellationToken cancellationToken);
}
