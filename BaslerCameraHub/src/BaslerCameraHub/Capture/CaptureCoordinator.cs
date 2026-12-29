using BaslerCameraHub.Cameras;

namespace BaslerCameraHub.Capture;

public sealed class CaptureCoordinator
{
    private readonly IReadOnlyList<ICameraDevice> _cameras;
    private readonly IReadOnlyDictionary<string, CameraSettings> _settings;
    private readonly FrameBuffer _buffer;
    private readonly TriggerManager _triggers;
    private readonly TimeSpan _pairingTimeout;
    private readonly string _spool;
    private readonly int _queueLimit;

    public CaptureCoordinator(IReadOnlyList<ICameraDevice> cameras, IReadOnlyList<CameraSettings> settings, FrameBuffer buffer, TriggerManager triggers, TimeSpan pairingTimeout, string spool, int queueLimit)
    {
        _cameras = cameras;
        _settings = settings.ToDictionary(item => item.Id, StringComparer.OrdinalIgnoreCase);
        _buffer = buffer;
        _triggers = triggers;
        _pairingTimeout = pairingTimeout;
        _spool = spool;
        _queueLimit = Math.Max(1, queueLimit);
    }

    public FrameBuffer Buffer => _buffer;
    public TriggerManager Triggers => _triggers;

    public async Task<CaptureCycle> TriggerAsync(string? requestId, CancellationToken cancellationToken)
    {
        if (!_triggers.TryBegin(requestId, out var existing))
        {
            return Copy(existing!, duplicate: true);
        }
        if (_buffer.Count >= _queueLimit)
            throw new QueueFullException();

        var grabbed = await Task.WhenAll(_cameras.OrderBy(item => item.Id).Select(camera => CaptureOneAsync(camera, requestId, cancellationToken)));
        var observations = grabbed.ToList();
        var complete = observations.Count > 0 && observations.All(item => item.CaptureStatus == "captured");
        var idle = observations.All(item => item.CaptureStatus is "timeout" or "missing");
        var cycle = new CaptureCycle
        {
            CycleId = $"cycle_{DateTimeOffset.UtcNow:yyyyMMddHHmmssfff}_{Guid.NewGuid().ToString("N")[..8]}",
            ClientRequestId = requestId,
            Status = complete ? "complete" : idle ? "idle" : "incomplete",
            Error = complete ? null : string.Join("; ", observations.Where(item => item.Error != null).Select(item => item.Error)),
            Observations = observations,
        };
        if (idle)
            return cycle;
        if (!_buffer.TryEnqueue(cycle))
        {
            RetainCycle(cycle);
            throw new QueueFullException();
        }
        _triggers.Remember(requestId, cycle);
        return cycle;
    }

    private async Task<CaptureObservation> CaptureOneAsync(ICameraDevice camera, string? requestId, CancellationToken cancellationToken)
    {
        var settings = _settings[camera.Id];
        CapturedFrame? frame = null;
        string status;
        string? error = null;
        try
        {
            if (!camera.IsConnected)
            {
                status = "missing";
                error = $"{camera.Id} is not connected.";
            }
            else
            {
                frame = await camera.GrabOneAsync(_pairingTimeout, cancellationToken);
                status = frame == null ? "timeout" : "captured";
                error = frame == null ? camera.LastError : null;
            }
        }
        catch (Exception exc)
        {
            status = "failed";
            error = exc.Message;
        }
        byte[]? png = null;
        if (frame != null)
        {
            try
            {
                png = ImageEncoder.ToPng(frame, settings.Orientation);
                Retain(requestId, camera.Id, frame, png);
            }
            catch (Exception exc)
            {
                status = "invalid";
                error = exc.Message;
                RetainRaw(requestId, camera.Id, frame);
            }
        }
        return new CaptureObservation
        {
            CameraId = camera.Id,
            CameraName = settings.Name,
            CaptureStatus = status,
            Error = error,
            Frame = frame,
            Png = png,
            FrameCounter = camera.FrameCounter,
            CapturedAt = frame?.CapturedAt,
        };
    }

    private static CaptureCycle Copy(CaptureCycle cycle, bool duplicate)
    {
        return new CaptureCycle
        {
            CycleId = cycle.CycleId,
            ClientRequestId = cycle.ClientRequestId,
            Status = cycle.Status,
            Error = cycle.Error,
            Observations = cycle.Observations,
            Duplicate = duplicate,
        };
    }

    private void Retain(string? requestId, string cameraId, CapturedFrame frame, byte[] png)
    {
        var folder = Path.Combine(_spool, string.IsNullOrWhiteSpace(requestId) ? "unkeyed" : requestId);
        Directory.CreateDirectory(folder);
        File.WriteAllBytes(Path.Combine(folder, cameraId + ".raw"), frame.Payload);
        File.WriteAllBytes(Path.Combine(folder, cameraId + ".png"), png);
    }

    private void RetainRaw(string? requestId, string cameraId, CapturedFrame frame)
    {
        var folder = Path.Combine(_spool, string.IsNullOrWhiteSpace(requestId) ? "unkeyed" : requestId);
        Directory.CreateDirectory(folder);
        File.WriteAllBytes(Path.Combine(folder, cameraId + ".raw"), frame.Payload);
    }

    private void RetainCycle(CaptureCycle cycle)
    {
        foreach (var item in cycle.Observations)
        {
            if (item.Frame != null && item.Png != null)
                Retain(cycle.CycleId, item.CameraId, item.Frame, item.Png);
        }
    }
}
