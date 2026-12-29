using System.Net;
using BaslerCameraHub.Cameras;
using Xunit;
using BaslerCameraHub.Capture;
using BaslerCameraHub.Communication;
using BaslerCameraHub.Monitoring;

namespace BaslerCameraHub.Tests;

public sealed class FakeCamera : ICameraDevice
{
    private long _frames;
    public string Id { get; init; } = "R1";
    public string SerialNumber { get; set; } = "";
    public string IpAddress { get; set; } = "";
    public bool IsConnected { get; set; } = true;
    public long FrameCounter => _frames;
    public long TriggerCounter { get; private set; }
    public long IncompleteFrames { get; private set; }
    public string? LastError { get; private set; }
    public DateTimeOffset? LastCapture { get; private set; }
    public bool Fail { get; set; }
    public TimeSpan GrabDelay { get; set; }

    public Task ConnectAsync(CancellationToken cancellationToken)
    {
        Fail = false;
        IsConnected = true;
        LastError = null;
        return Task.CompletedTask;
    }

    public Task DisconnectAsync()
    {
        IsConnected = false;
        return Task.CompletedTask;
    }

    public async Task<CapturedFrame?> GrabOneAsync(TimeSpan timeout, CancellationToken cancellationToken)
    {
        TriggerCounter++;
        if (Fail)
        {
            LastError = "disconnected";
            IsConnected = false;
            IncompleteFrames++;
            throw new IOException("disconnected");
        }
        if (GrabDelay > timeout)
        {
            await Task.Delay(timeout, cancellationToken);
            LastError = "timeout";
            IncompleteFrames++;
            return null;
        }
        if (GrabDelay > TimeSpan.Zero)
            await Task.Delay(GrabDelay, cancellationToken);
        _frames++;
        LastCapture = DateTimeOffset.Now;
        return new CapturedFrame
        {
            CameraId = Id,
            PixelFormat = "Mono8",
            Width = 2,
            Height = 2,
            Payload = [10, 20, 30, 40],
            CapturedAt = LastCapture.Value,
            FrameNumber = _frames,
        };
    }
}

public class HubTests
{
    private static List<CameraSettings> Settings() =>
    [
        new() { Id = "R1", Name = "CAM-03", DeviceUserId = "CAM-03_R1", SerialNumber = "R1-SERIAL", Orientation = "none" },
        new() { Id = "R2", Name = "CAM-04", DeviceUserId = "CAM-04_R2", SerialNumber = "R2-SERIAL", Orientation = "none" },
    ];

    [Fact]
    public void Discovery_binds_by_serial_not_list_order()
    {
        var discovered = new List<DiscoveredCamera>
        {
            new() { SerialNumber = "R2-SERIAL", DeviceUserId = "CAM-04_R2", IpAddress = "192.168.10.4" },
            new() { SerialNumber = "R1-SERIAL", DeviceUserId = "CAM-03_R1", IpAddress = "192.168.10.3" },
        };
        var bound = new CameraManager().Bind(Settings(), discovered);
        Assert.Equal("bound", bound[0].State);
        Assert.Equal("R1-SERIAL", bound[0].Device!.SerialNumber);
        Assert.Equal("R2-SERIAL", bound[1].Device!.SerialNumber);
    }

    [Fact]
    public void DeviceUserId_binds_when_serial_is_not_configured()
    {
        var settings = Settings();
        settings[0].SerialNumber = "";
        settings[1].SerialNumber = "";
        var discovered = new List<DiscoveredCamera>
        {
            new() { SerialNumber = "AAA", DeviceUserId = "CAM-04_R2" },
            new() { SerialNumber = "BBB", DeviceUserId = "CAM-03_R1" },
        };
        var bound = new CameraManager().Bind(settings, discovered);
        Assert.Equal("BBB", bound[0].Device!.SerialNumber);
        Assert.Equal("AAA", bound[1].Device!.SerialNumber);
    }

    [Fact]
    public void Missing_camera_is_not_replaced_by_another_device()
    {
        var settings = Settings();
        settings[1].SerialNumber = "NOT-PRESENT";
        var discovered = new List<DiscoveredCamera> { new() { SerialNumber = "R1-SERIAL", DeviceUserId = "CAM-03_R1" } };
        var bound = new CameraManager().Bind(settings, discovered);
        Assert.Equal("bound", bound[0].State);
        Assert.Equal("missing", bound[1].State);
    }

    [Fact]
    public async Task Pairing_timeout_keeps_the_successful_frame()
    {
        var cameras = new List<FakeCamera>
        {
            new() { Id = "R1" },
            new() { Id = "R2", GrabDelay = TimeSpan.FromSeconds(5) },
        };
        var cycle = await Coordinator(cameras, limit: 4).TriggerAsync(null, CancellationToken.None);
        Assert.Equal("incomplete", cycle.Status);
        Assert.Equal("captured", cycle.Observations.Single(item => item.CameraId == "R1").CaptureStatus);
        Assert.Equal("timeout", cycle.Observations.Single(item => item.CameraId == "R2").CaptureStatus);
        Assert.NotNull(cycle.Observations.Single(item => item.CameraId == "R1").Png);
    }

    [Fact]
    public async Task Disconnect_marks_the_failed_camera_and_keeps_the_other()
    {
        var cameras = new List<FakeCamera>
        {
            new() { Id = "R1", Fail = true },
            new() { Id = "R2" },
        };
        var cycle = await Coordinator(cameras, limit: 4).TriggerAsync(null, CancellationToken.None);
        Assert.Equal("incomplete", cycle.Status);
        Assert.Equal("failed", cycle.Observations.Single(item => item.CameraId == "R1").CaptureStatus);
        Assert.Equal("captured", cycle.Observations.Single(item => item.CameraId == "R2").CaptureStatus);
        Assert.False(cameras[0].IsConnected);
    }

    [Fact]
    public async Task Reconnect_clears_the_failure_flag()
    {
        var camera = new FakeCamera { Id = "R1", Fail = true, IsConnected = false };
        await camera.ConnectAsync(CancellationToken.None);
        Assert.True(camera.IsConnected);
        Assert.False(camera.Fail);
    }

    [Fact]
    public async Task Duplicate_trigger_returns_the_original_cycle()
    {
        var cameras = new List<FakeCamera> { new() { Id = "R1" }, new() { Id = "R2" } };
        var coordinator = Coordinator(cameras, limit: 4);
        var first = await coordinator.TriggerAsync("same", CancellationToken.None);
        var second = await coordinator.TriggerAsync("same", CancellationToken.None);
        Assert.Equal(first.CycleId, second.CycleId);
        Assert.True(second.Duplicate);
        Assert.Equal(1, cameras[0].FrameCounter);
    }

    [Fact]
    public async Task Frame_counters_increase_once_per_grab()
    {
        var cameras = new List<FakeCamera> { new() { Id = "R1" }, new() { Id = "R2" } };
        await Coordinator(cameras, limit: 4).TriggerAsync(null, CancellationToken.None);
        Assert.Equal(1, cameras[0].FrameCounter);
        Assert.Equal(1, cameras[1].FrameCounter);
        Assert.Equal(1, cameras[0].TriggerCounter);
    }

    [Fact]
    public async Task Queue_full_keeps_the_existing_cycle()
    {
        var cameras = new List<FakeCamera> { new() { Id = "R1" }, new() { Id = "R2" } };
        var coordinator = Coordinator(cameras, limit: 1);
        var first = await coordinator.TriggerAsync("one", CancellationToken.None);
        await Assert.ThrowsAsync<QueueFullException>(() => coordinator.TriggerAsync("two", CancellationToken.None));
        Assert.Equal(first.CycleId, coordinator.Buffer.Dequeue()!.CycleId);
        Assert.Null(coordinator.Buffer.Dequeue());
        Assert.Equal(1, cameras[0].FrameCounter);
    }

    [Fact]
    public async Task Consecutive_cycles_have_distinct_ids()
    {
        var cameras = new List<FakeCamera> { new() { Id = "R1" }, new() { Id = "R2" } };
        var coordinator = Coordinator(cameras, limit: 4);
        var first = await coordinator.TriggerAsync(null, CancellationToken.None);
        var second = await coordinator.TriggerAsync(null, CancellationToken.None);
        Assert.NotEqual(first.CycleId, second.CycleId);
        Assert.Equal("complete", first.Status);
        Assert.Equal("complete", second.Status);
    }

    [Fact]
    public async Task Upload_retries_then_reports_flask_unavailable()
    {
        var calls = 0;
        var client = new FlaskApiClient(new HttpClient(new StubHandler(_ =>
        {
            calls++;
            throw new HttpRequestException("down");
        })) { BaseAddress = new Uri("http://127.0.0.1:5000/") }, "token", 3);
        var result = await client.UploadAsync(SampleCycle(), CancellationToken.None);
        Assert.False(result.Accepted);
        Assert.True(result.RetainedLocally);
        Assert.Equal(3, calls);
    }

    [Fact]
    public async Task Invalid_project_response_is_not_retried()
    {
        var calls = 0;
        var client = new FlaskApiClient(new HttpClient(new StubHandler(_ =>
        {
            calls++;
            return new HttpResponseMessage(HttpStatusCode.Conflict) { Content = new StringContent("armed project missing") };
        })) { BaseAddress = new Uri("http://127.0.0.1:5000/") }, "token", 3);
        var result = await client.UploadAsync(SampleCycle(), CancellationToken.None);
        Assert.Equal(409, result.StatusCode);
        Assert.False(result.Retryable);
        Assert.Equal(1, calls);
        Assert.True(result.RetainedLocally);
    }

    [Fact]
    public void Unknown_pixel_format_is_rejected()
    {
        var frame = new CapturedFrame { CameraId = "R1", PixelFormat = "Unknown12", Width = 2, Height = 2, Payload = new byte[8] };
        Assert.Throws<InvalidOperationException>(() => ImageEncoder.ToPng(frame, "none"));
    }

    [Fact]
    public void Mono8_png_is_lossless_container()
    {
        var frame = new CapturedFrame { CameraId = "R1", PixelFormat = "Mono8", Width = 2, Height = 2, Payload = [1, 2, 3, 4] };
        var png = ImageEncoder.ToPng(frame, "none");
        Assert.Equal(new byte[] { 137, 80, 78, 71 }, png.Take(4).ToArray());
    }

    private static CaptureCoordinator Coordinator(List<FakeCamera> cameras, int limit)
    {
        return new CaptureCoordinator(
            cameras,
            Settings(),
            new FrameBuffer(limit),
            new TriggerManager(),
            TimeSpan.FromMilliseconds(30),
            Path.Combine(Path.GetTempPath(), "basler-hub-tests", Guid.NewGuid().ToString("N")),
            limit);
    }

    private static CaptureCycle SampleCycle() => new()
    {
        CycleId = "cycle-test",
        Status = "complete",
        Observations =
        [
            new CaptureObservation { CameraId = "R1", CameraName = "CAM-03", CaptureStatus = "captured", Png = [1, 2, 3], FrameCounter = 1 },
            new CaptureObservation { CameraId = "R2", CameraName = "CAM-04", CaptureStatus = "captured", Png = [4, 5, 6], FrameCounter = 1 },
        ],
    };

    private sealed class StubHandler : HttpMessageHandler
    {
        private readonly Func<HttpRequestMessage, HttpResponseMessage> _send;
        public StubHandler(Func<HttpRequestMessage, HttpResponseMessage> send) => _send = send;
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
            => Task.FromResult(_send(request));
    }
}
