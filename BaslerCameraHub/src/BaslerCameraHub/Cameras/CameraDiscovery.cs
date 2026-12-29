namespace BaslerCameraHub.Cameras;

public interface ICameraDiscovery
{
    IReadOnlyList<DiscoveredCamera> Enumerate();
}

public sealed class EmptyDiscovery : ICameraDiscovery
{
    public IReadOnlyList<DiscoveredCamera> Enumerate() => [];
}

#if PYLON
public sealed class PylonDiscovery : ICameraDiscovery
{
    public IReadOnlyList<DiscoveredCamera> Enumerate()
    {
        var found = new List<DiscoveredCamera>();
        foreach (Basler.Pylon.ICameraInfo info in Basler.Pylon.CameraFinder.Enumerate())
        {
            found.Add(new DiscoveredCamera
            {
                SerialNumber = info[Basler.Pylon.CameraInfoKey.SerialNumber] ?? "",
                ModelName = info[Basler.Pylon.CameraInfoKey.ModelName] ?? "",
                DeviceUserId = info[Basler.Pylon.CameraInfoKey.UserDefinedName] ?? "",
                IpAddress = info[Basler.Pylon.CameraInfoKey.DeviceIpAddress] ?? "",
            });
        }
        return found;
    }
}
#endif
