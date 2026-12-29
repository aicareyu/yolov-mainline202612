namespace BaslerCameraHub.Capture;

public sealed class TriggerManager
{
    private readonly object _gate = new();
    private readonly Dictionary<string, CaptureCycle> _requests = new();
    private long _triggers;

    public long TriggerCount
    {
        get { lock (_gate) return _triggers; }
    }

    public bool TryBegin(string? requestId, out CaptureCycle? existing)
    {
        lock (_gate)
        {
            if (!string.IsNullOrWhiteSpace(requestId) && _requests.TryGetValue(requestId, out var prior))
            {
                existing = prior;
                return false;
            }
            _triggers++;
            existing = null;
            return true;
        }
    }

    public void Remember(string? requestId, CaptureCycle cycle)
    {
        if (string.IsNullOrWhiteSpace(requestId))
            return;
        lock (_gate)
            _requests[requestId] = cycle;
    }
}
