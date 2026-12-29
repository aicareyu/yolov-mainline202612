#if PYLON
using Basler.Pylon;
#endif

namespace BaslerCameraHub.Cameras;

#if PYLON
public sealed class BaslerCamera : ICameraDevice, IDisposable
{
    private readonly CameraSettings _settings;
    private readonly HubOptions _options;
    private readonly object _gate = new();
    private Basler.Pylon.Camera? _camera;
    private long _frames;
    private long _triggers;
    private long _incomplete;
    private string? _error;
    private DateTimeOffset? _lastCapture;
    private string _serial = "";
    private string _ip = "";
    private string _pixelFormat = "";

    public BaslerCamera(CameraSettings settings, HubOptions options)
    {
        _settings = settings;
        _options = options;
        Id = settings.Id;
    }

    public string Id { get; }
    public string SerialNumber => _serial;
    public string IpAddress => _ip;
    public bool IsConnected { get; private set; }
    public long FrameCounter => Interlocked.Read(ref _frames);
    public long TriggerCounter => Interlocked.Read(ref _triggers);
    public long IncompleteFrames => Interlocked.Read(ref _incomplete);
    public string? LastError => _error;
    public DateTimeOffset? LastCapture => _lastCapture;

    public Task ConnectAsync(CancellationToken cancellationToken)
    {
        return Task.Run(() =>
        {
            lock (_gate)
            {
                Close();
                var info = Find();
                if (info == null)
                {
                    IsConnected = false;
                    _error = $"Camera {Id} was not found by serial or DeviceUserID.";
                    return;
                }
                _camera = new Basler.Pylon.Camera(info);
                _camera.Open();
                _serial = _camera.CameraInfo[Basler.Pylon.CameraInfoKey.SerialNumber] ?? "";
                _ip = _camera.CameraInfo[Basler.Pylon.CameraInfoKey.DeviceIpAddress] ?? "";
                Apply(_camera);
                _pixelFormat = _camera.Parameters[Basler.Pylon.PLCamera.PixelFormat].GetValue();
                _camera.StreamGrabber.Start(Basler.Pylon.GrabStrategy.OneByOne, Basler.Pylon.GrabLoop.ProvidedByUser);
                IsConnected = true;
                _error = null;
            }
        }, cancellationToken);
    }

    public Task DisconnectAsync()
    {
        lock (_gate)
        {
            Close();
            IsConnected = false;
        }
        return Task.CompletedTask;
    }

    public Task<CapturedFrame?> GrabOneAsync(TimeSpan timeout, CancellationToken cancellationToken)
    {
        return Task.Run(() =>
        {
            lock (_gate)
            {
                if (_camera == null || !IsConnected)
                {
                    _error = $"{Id} is not connected.";
                    return null;
                }
                Interlocked.Increment(ref _triggers);
                try
                {
                    using var grab = _camera.StreamGrabber.RetrieveResult((int)timeout.TotalMilliseconds, Basler.Pylon.TimeoutHandling.Return);
                    if (grab == null || !grab.GrabSucceeded)
                    {
                        Interlocked.Increment(ref _incomplete);
                        _error = grab == null ? $"{Id} timed out." : grab.ErrorDescription;
                        return null;
                    }
                    using var container = grab.Container;
                    using var component = container.GetFirstImageDataComponent();
                    var copy = component.AsReadOnlySpan().ToArray();
                    var format = string.IsNullOrWhiteSpace(_pixelFormat)
                        ? component.PixelTypeValue.ToString()
                        : _pixelFormat;
                    Interlocked.Increment(ref _frames);
                    _lastCapture = DateTimeOffset.Now;
                    return new CapturedFrame
                    {
                        CameraId = Id,
                        PixelFormat = format ?? "",
                        Width = (int)component.Width,
                        Height = (int)component.Height,
                        Payload = copy,
                        CapturedAt = _lastCapture.Value,
                        FrameNumber = FrameCounter,
                    };
                }
                catch (Exception exc)
                {
                    IsConnected = false;
                    _error = exc.Message;
                    Interlocked.Increment(ref _incomplete);
                    return null;
                }
            }
        }, cancellationToken);
    }

    public void Dispose() => DisconnectAsync().GetAwaiter().GetResult();

    private Basler.Pylon.ICameraInfo? Find()
    {
        foreach (var info in Basler.Pylon.CameraFinder.Enumerate())
        {
            var serial = info[Basler.Pylon.CameraInfoKey.SerialNumber] ?? "";
            var user = info[Basler.Pylon.CameraInfoKey.UserDefinedName] ?? "";
            if (!string.IsNullOrWhiteSpace(_settings.SerialNumber)
                && string.Equals(serial, _settings.SerialNumber, StringComparison.OrdinalIgnoreCase))
            {
                return info;
            }
            if (string.IsNullOrWhiteSpace(_settings.SerialNumber)
                && string.Equals(user, _settings.DeviceUserId, StringComparison.Ordinal))
            {
                return info;
            }
        }
        return null;
    }

    private void Apply(Basler.Pylon.Camera camera)
    {
        camera.Parameters[Basler.Pylon.PLCameraInstance.MaxNumBuffer].TrySetValue(_settings.BufferCount);
        camera.Parameters[Basler.Pylon.PLCamera.TriggerMode].TrySetValue(Basler.Pylon.PLCamera.TriggerMode.On);
        camera.Parameters[Basler.Pylon.PLCamera.TriggerSelector].TrySetValue(Basler.Pylon.PLCamera.TriggerSelector.FrameStart);
        camera.Parameters[Basler.Pylon.PLCamera.TriggerSource].TrySetValue(_settings.TriggerSource);
        camera.Parameters[Basler.Pylon.PLCamera.TriggerActivation].TrySetValue(_settings.TriggerActivation);
        if (camera.Parameters.Contains(Basler.Pylon.PLCamera.ExposureTime))
            camera.Parameters[Basler.Pylon.PLCamera.ExposureTime].TrySetValue((double)_settings.ExposureTimeUs);
        else if (camera.Parameters.Contains(Basler.Pylon.PLCamera.ExposureTimeAbs))
            camera.Parameters[Basler.Pylon.PLCamera.ExposureTimeAbs].TrySetValue((double)_settings.ExposureTimeUs);
        if (camera.Parameters.Contains(Basler.Pylon.PLCamera.Gain))
            camera.Parameters[Basler.Pylon.PLCamera.Gain].TrySetValue(_settings.Gain);
        else if (camera.Parameters.Contains(Basler.Pylon.PLCamera.GainAbs))
            camera.Parameters[Basler.Pylon.PLCamera.GainAbs].TrySetValue(_settings.Gain);
        if (_options.ApplyPacketSize && camera.Parameters.Contains(Basler.Pylon.PLCamera.GevSCPSPacketSize))
            camera.Parameters[Basler.Pylon.PLCamera.GevSCPSPacketSize].TrySetValue(_settings.PacketSize);
        if (camera.Parameters.Contains(Basler.Pylon.PLCamera.GammaEnable))
            camera.Parameters[Basler.Pylon.PLCamera.GammaEnable].TrySetValue(false);
        if (camera.Parameters.Contains(Basler.Pylon.PLCamera.LUTEnable))
            camera.Parameters[Basler.Pylon.PLCamera.LUTEnable].TrySetValue(false);
        if (_options.Line2Strobe && camera.Parameters.Contains(Basler.Pylon.PLCamera.LineSelector))
        {
            camera.Parameters[Basler.Pylon.PLCamera.LineSelector].TrySetValue(Basler.Pylon.PLCamera.LineSelector.Line2);
            camera.Parameters[Basler.Pylon.PLCamera.LineSource].TrySetValue(Basler.Pylon.PLCamera.LineSource.ExposureActive);
        }
    }

    private void Close()
    {
        if (_camera == null)
            return;
        try
        {
            if (_camera.StreamGrabber.IsGrabbing)
                _camera.StreamGrabber.Stop();
            if (_camera.IsOpen)
                _camera.Close();
        }
        catch (Exception exc)
        {
            _error = exc.Message;
        }
        _camera.Dispose();
        _camera = null;
    }
}
#endif
