namespace BaslerCameraHub.Monitoring;

public sealed class CameraEventLogger
{
    private readonly string _path;
    private readonly object _gate = new();

    public CameraEventLogger(string path)
    {
        _path = path;
        var directory = Path.GetDirectoryName(path);
        if (!string.IsNullOrWhiteSpace(directory))
            Directory.CreateDirectory(directory);
    }

    public void Write(string message)
    {
        var line = $"{DateTimeOffset.Now:O} {message}{Environment.NewLine}";
        lock (_gate)
            File.AppendAllText(_path, line);
    }
}
