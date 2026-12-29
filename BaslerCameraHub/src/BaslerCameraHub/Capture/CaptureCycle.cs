using BaslerCameraHub.Cameras;

namespace BaslerCameraHub.Capture;

public sealed class CaptureObservation
{
    public required string CameraId { get; init; }
    public required string CameraName { get; init; }
    public required string CaptureStatus { get; init; }
    public string? Error { get; init; }
    public CapturedFrame? Frame { get; init; }
    public byte[]? Png { get; init; }
    public long FrameCounter { get; init; }
    public DateTimeOffset? CapturedAt { get; init; }
}

public sealed class CaptureCycle
{
    public required string CycleId { get; init; }
    public string? ClientRequestId { get; init; }
    public required string Status { get; init; }
    public string? Error { get; init; }
    public required IReadOnlyList<CaptureObservation> Observations { get; init; }
    public bool Duplicate { get; init; }
}

public sealed class QueueFullException : Exception
{
    public QueueFullException() : base("The inspection queue is full. This cycle was not started and earlier cycles were kept.")
    {
    }
}
