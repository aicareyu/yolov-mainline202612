using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using BaslerCameraHub.Capture;

namespace BaslerCameraHub.Communication;

public sealed class FlaskApiClient
{
    private readonly HttpClient _http;
    private readonly string _token;
    private readonly int _attempts;

    public FlaskApiClient(HttpClient http, string token, int attempts)
    {
        _http = http;
        _token = token;
        _attempts = Math.Max(1, attempts);
    }

    public async Task<UploadResult> UploadAsync(CaptureCycle cycle, CancellationToken cancellationToken)
    {
        UploadResult? last = null;
        for (var attempt = 1; attempt <= _attempts; attempt++)
        {
            try
            {
                last = await SendAsync(cycle, cancellationToken);
            }
            catch (Exception exc) when (exc is HttpRequestException or TaskCanceledException)
            {
                last = new UploadResult
                {
                    Accepted = false,
                    Retryable = true,
                    StatusCode = 0,
                    Detail = "Flask is unavailable.",
                    RetainedLocally = true,
                };
            }
            if (last.Accepted || !last.Retryable)
                return last;
            if (attempt < _attempts)
                await Task.Delay(TimeSpan.FromMilliseconds(200 * attempt), cancellationToken);
        }
        return last ?? new UploadResult { Detail = "Upload did not run.", RetainedLocally = true, Retryable = true };
    }

    private async Task<UploadResult> SendAsync(CaptureCycle cycle, CancellationToken cancellationToken)
    {
        using var body = new MultipartFormDataContent();
        var metadata = new
        {
            cycleId = cycle.CycleId,
            clientRequestId = cycle.ClientRequestId,
            status = cycle.Status,
            error = cycle.Error,
            observations = cycle.Observations.Select(item => new
            {
                cameraId = item.CameraId,
                cameraName = item.CameraName,
                captureStatus = item.CaptureStatus,
                error = item.Error,
                capturedAt = item.CapturedAt,
                frameCounter = item.FrameCounter,
                pixelFormat = item.Frame?.PixelFormat,
                width = item.Frame?.Width,
                height = item.Frame?.Height,
            }),
        };
        body.Add(new StringContent(JsonSerializer.Serialize(metadata), Encoding.UTF8, "application/json"), "metadata");
        foreach (var item in cycle.Observations)
        {
            if (item.Png == null)
                continue;
            var file = new ByteArrayContent(item.Png);
            file.Headers.ContentType = new MediaTypeHeaderValue("image/png");
            body.Add(file, item.CameraId, item.CameraId + ".png");
        }
        using var request = new HttpRequestMessage(HttpMethod.Post, "camera-hub/cycles") { Content = body };
        if (!string.IsNullOrWhiteSpace(_token))
            request.Headers.TryAddWithoutValidation("X-Camera-Hub-Token", _token);
        using var response = await _http.SendAsync(request, cancellationToken);
        var text = await response.Content.ReadAsStringAsync(cancellationToken);
        var code = (int)response.StatusCode;
        if (response.IsSuccessStatusCode)
            return new UploadResult { Accepted = true, StatusCode = code, Detail = text };
        var permanent = code == 401 || code == 409 || code == 400;
        return new UploadResult
        {
            Accepted = false,
            Retryable = !permanent,
            StatusCode = code,
            Detail = text,
            RetainedLocally = true,
        };
    }
}
