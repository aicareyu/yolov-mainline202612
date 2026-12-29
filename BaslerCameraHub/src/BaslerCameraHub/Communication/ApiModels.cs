namespace BaslerCameraHub.Communication;

public sealed class UploadResult
{
    public bool Accepted { get; init; }
    public bool Retryable { get; init; }
    public int StatusCode { get; init; }
    public string Detail { get; init; } = "";
    public bool RetainedLocally { get; init; }
}
