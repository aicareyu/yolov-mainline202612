namespace BaslerCameraHub.Cameras;

public sealed class CameraSettings
{
    public string Id { get; set; } = "";
    public string Name { get; set; } = "";
    public string DeviceUserId { get; set; } = "";
    public string SerialNumber { get; set; } = "";
    public string IpAddress { get; set; } = "";
    public int Width { get; set; } = 2448;
    public int Height { get; set; } = 2048;
    public string PixelFormat { get; set; } = "";
    public int ExposureTimeUs { get; set; } = 1000;
    public double Gain { get; set; }
    public string TriggerSource { get; set; } = "Line1";
    public string TriggerActivation { get; set; } = "RisingEdge";
    public int PacketSize { get; set; } = 8192;
    public int BufferCount { get; set; } = 16;
    public string Orientation { get; set; } = "none";
    public bool Enabled { get; set; } = true;
    public double[] WhiteBalance { get; set; } = [1, 1, 1];
}

public sealed class HubOptions
{
    public string ListenUrl { get; set; } = "http://127.0.0.1:5088/";
    public string FlaskBaseUrl { get; set; } = "http://127.0.0.1:5000";
    public string HubToken { get; set; } = "";
    public int PairingTimeoutMs { get; set; } = 300;
    public int AcquisitionTimeoutMs { get; set; } = 1000;
    public int HeartbeatTimeoutMs { get; set; } = 3000;
    public int InspectionQueueLimit { get; set; } = 4;
    public int UploadAttempts { get; set; } = 3;
    public bool ApplyPacketSize { get; set; }
    public bool Line2Strobe { get; set; }
    public bool GammaEnabled { get; set; }
    public bool LutEnabled { get; set; }
    public List<CameraSettings> Cameras { get; set; } = [];
}

public sealed class DiscoveredCamera
{
    public string SerialNumber { get; set; } = "";
    public string ModelName { get; set; } = "";
    public string DeviceUserId { get; set; } = "";
    public string IpAddress { get; set; } = "";
    public string PixelFormat { get; set; } = "";
}

public sealed class CapturedFrame
{
    public required string CameraId { get; init; }
    public required string PixelFormat { get; init; }
    public int Width { get; init; }
    public int Height { get; init; }
    public required byte[] Payload { get; init; }
    public DateTimeOffset CapturedAt { get; init; }
    public long FrameNumber { get; init; }
}
