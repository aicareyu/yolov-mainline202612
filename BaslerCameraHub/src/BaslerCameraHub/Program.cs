using System.Net;
using System.Text;
using System.Text.Json;
using BaslerCameraHub.Cameras;
using BaslerCameraHub.Capture;
using BaslerCameraHub.Communication;
using BaslerCameraHub.Monitoring;

var options = LoadOptions();
var discovery = CreateDiscovery();
var discovered = discovery.Enumerate();
var bindings = new CameraManager().Bind(options.Cameras, discovered);
var logger = new CameraEventLogger(Path.Combine(AppContext.BaseDirectory, "logs", "camera-hub.log"));
foreach (var binding in bindings)
    logger.Write($"{binding.Settings.Id} {binding.State} {binding.Detail}");

var devices = await OpenCamerasAsync(bindings, options, logger);
var monitor = new CameraHealthMonitor(devices, options.Cameras);
using var listener = new HttpListener();
var prefix = options.ListenUrl.EndsWith('/') ? options.ListenUrl : options.ListenUrl + "/";
listener.Prefixes.Add(prefix);
listener.Start();
Console.WriteLine($"Basler Camera Hub listening on {prefix}");
Console.WriteLine("PHYSICAL CAMERA MODE. Folder simulation stays in the Flask application.");
if (devices.Count > 0)
    _ = Task.Run(() => RunCaptureAsync(devices, options, logger, monitor));

while (true)
{
    var context = await listener.GetContextAsync();
    var path = context.Request.Url?.AbsolutePath ?? "";
    if (!path.Equals("/health", StringComparison.OrdinalIgnoreCase))
    {
        context.Response.StatusCode = 404;
        context.Response.Close();
        continue;
    }
    var cameras = devices.Count == 0
        ? bindings.Select(binding => new CameraHealth
        {
            Id = binding.Settings.Id,
            Name = binding.Settings.Name,
            DeviceUserId = binding.Settings.DeviceUserId,
            Connected = false,
            SerialNumber = binding.Device?.SerialNumber ?? "",
            IpAddress = binding.Device?.IpAddress ?? binding.Settings.IpAddress,
            Error = binding.Detail,
        }).ToList()
        : monitor.Snapshot().ToList();
    var payload = JsonSerializer.Serialize(new
    {
        mode = "PHYSICAL CAMERA MODE",
        simulation = false,
        pylonBuild = PylonBuild(),
        discovered = discovered.Count,
        cameras,
    }, new JsonSerializerOptions { PropertyNamingPolicy = JsonNamingPolicy.CamelCase });
    var bytes = Encoding.UTF8.GetBytes(payload);
    context.Response.ContentType = "application/json";
    context.Response.ContentLength64 = bytes.Length;
    context.Response.OutputStream.Write(bytes);
    context.Response.Close();
}

static HubOptions LoadOptions()
{
    var path = Path.Combine(AppContext.BaseDirectory, "Configuration", "appsettings.json");
    if (!File.Exists(path))
        path = Path.Combine(Directory.GetCurrentDirectory(), "Configuration", "appsettings.json");
    var json = File.ReadAllText(path);
    return JsonSerializer.Deserialize<HubOptions>(json, new JsonSerializerOptions { PropertyNameCaseInsensitive = true }) ?? new HubOptions();
}

static ICameraDiscovery CreateDiscovery()
{
#if PYLON
    return new PylonDiscovery();
#else
    return new EmptyDiscovery();
#endif
}

static bool PylonBuild()
{
#if PYLON
    return true;
#else
    return false;
#endif
}

static async Task<List<ICameraDevice>> OpenCamerasAsync(IReadOnlyList<CameraBinding> bindings, HubOptions options, CameraEventLogger logger)
{
    var devices = new List<ICameraDevice>();
#if PYLON
    foreach (var binding in bindings.Where(item => item.State == "bound"))
    {
        var camera = new BaslerCamera(binding.Settings, options);
        await camera.ConnectAsync(CancellationToken.None);
        logger.Write($"{camera.Id} {(camera.IsConnected ? "connected " + camera.SerialNumber : "not connected: " + camera.LastError)}");
        devices.Add(camera);
    }
#else
    logger.Write("Pylon is not referenced in this build. Physical cameras stay disconnected.");
    await Task.CompletedTask;
#endif
    return devices;
}

static async Task RunCaptureAsync(List<ICameraDevice> devices, HubOptions options, CameraEventLogger logger, CameraHealthMonitor monitor)
{
    var buffer = new FrameBuffer(options.InspectionQueueLimit);
    var coordinator = new CaptureCoordinator(
        devices,
        options.Cameras,
        buffer,
        new TriggerManager(),
        TimeSpan.FromMilliseconds(options.PairingTimeoutMs),
        Path.Combine(AppContext.BaseDirectory, "spool"),
        options.InspectionQueueLimit);
    using var http = new HttpClient { BaseAddress = new Uri(options.FlaskBaseUrl.TrimEnd('/') + "/"), Timeout = TimeSpan.FromSeconds(30) };
    var client = new FlaskApiClient(http, options.HubToken, options.UploadAttempts);
    while (true)
    {
        try
        {
            var pending = buffer.Peek();
            if (pending != null)
            {
                var result = await client.UploadAsync(pending, CancellationToken.None);
                logger.Write($"upload {pending.CycleId} accepted={result.Accepted} status={result.StatusCode} {result.Detail}");
                if (result.Accepted)
                    buffer.Dequeue();
                else
                    await Task.Delay(500);
                continue;
            }
            if (devices.All(item => !item.IsConnected))
            {
                logger.Write("No camera is connected. Retrying.");
                await monitor.ReconnectAsync(CancellationToken.None);
                await Task.Delay(options.HeartbeatTimeoutMs);
                continue;
            }
            var cycle = await coordinator.TriggerAsync(null, CancellationToken.None);
            if (cycle.Status != "idle")
                logger.Write($"cycle {cycle.CycleId} {cycle.Status} {cycle.Error}");
        }
        catch (QueueFullException ex)
        {
            logger.Write(ex.Message);
            await Task.Delay(200);
        }
        catch (Exception ex)
        {
            logger.Write("capture loop " + ex.Message);
            await Task.Delay(options.HeartbeatTimeoutMs);
        }
    }
}
