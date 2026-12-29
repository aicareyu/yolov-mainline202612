namespace BaslerCameraHub.Capture;

public sealed class FrameBuffer
{
    private readonly int _limit;
    private readonly Queue<CaptureCycle> _inspection = new();
    private readonly object _gate = new();
    private CaptureCycle? _preview;
    private int _previewDropped;

    public FrameBuffer(int limit)
    {
        _limit = Math.Max(1, limit);
    }

    public int Count
    {
        get { lock (_gate) return _inspection.Count; }
    }

    public int PreviewDropped
    {
        get { lock (_gate) return _previewDropped; }
    }

    public bool TryEnqueue(CaptureCycle cycle)
    {
        lock (_gate)
        {
            if (_preview != null)
                _previewDropped++;
            _preview = cycle;
            if (_inspection.Count >= _limit)
                return false;
            _inspection.Enqueue(cycle);
            return true;
        }
    }

    public CaptureCycle? Peek()
    {
        lock (_gate)
        {
            return _inspection.Count == 0 ? null : _inspection.Peek();
        }
    }

    public CaptureCycle? Dequeue()
    {
        lock (_gate)
        {
            return _inspection.Count == 0 ? null : _inspection.Dequeue();
        }
    }
}
