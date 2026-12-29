using System.IO.Compression;
using System.Text;

namespace BaslerCameraHub.Capture;

public static class ImageEncoder
{
    public static byte[] ToPng(Cameras.CapturedFrame frame, string orientation)
    {
        var rgb = ToRgb(frame);
        rgb = Orient(rgb, frame.Width, frame.Height, orientation, out var width, out var height);
        return WritePng(rgb, width, height);
    }

    private static byte[] ToRgb(Cameras.CapturedFrame frame)
    {
        var format = frame.PixelFormat ?? "";
        if (format.Contains("Mono8", StringComparison.OrdinalIgnoreCase))
        {
            var rgb = new byte[frame.Width * frame.Height * 3];
            for (var i = 0; i < frame.Width * frame.Height && i < frame.Payload.Length; i++)
            {
                rgb[i * 3] = frame.Payload[i];
                rgb[i * 3 + 1] = frame.Payload[i];
                rgb[i * 3 + 2] = frame.Payload[i];
            }
            return rgb;
        }
        var pattern = BayerPattern(format);
        if (pattern == null)
            throw new InvalidOperationException($"Pixel format '{format}' was read from the camera and is not a known 8-bit Bayer or Mono8 layout.");
        return Demosaic(frame.Payload, frame.Width, frame.Height, pattern);
    }

    private static string? BayerPattern(string format)
    {
        if (format.Contains("BayerRG", StringComparison.OrdinalIgnoreCase)) return "RG";
        if (format.Contains("BayerBG", StringComparison.OrdinalIgnoreCase)) return "BG";
        if (format.Contains("BayerGR", StringComparison.OrdinalIgnoreCase)) return "GR";
        if (format.Contains("BayerGB", StringComparison.OrdinalIgnoreCase)) return "GB";
        return null;
    }

    private static byte[] Demosaic(byte[] source, int width, int height, string pattern)
    {
        var rgb = new byte[width * height * 3];
        byte At(int x, int y) => source[Math.Clamp(y, 0, height - 1) * width + Math.Clamp(x, 0, width - 1)];
        for (var y = 0; y < height; y++)
        {
            for (var x = 0; x < width; x++)
            {
                var (r, g, b) = Sample(x, y, pattern, At);
                var offset = (y * width + x) * 3;
                rgb[offset] = r;
                rgb[offset + 1] = g;
                rgb[offset + 2] = b;
            }
        }
        return rgb;
    }

    private static (byte R, byte G, byte B) Sample(int x, int y, string pattern, Func<int, int, byte> at)
    {
        var evenRow = y % 2 == 0;
        var evenCol = x % 2 == 0;
        var channel = pattern switch
        {
            "RG" => evenRow ? (evenCol ? "R" : "G") : (evenCol ? "G" : "B"),
            "BG" => evenRow ? (evenCol ? "B" : "G") : (evenCol ? "G" : "R"),
            "GR" => evenRow ? (evenCol ? "G" : "R") : (evenCol ? "B" : "G"),
            _ => evenRow ? (evenCol ? "G" : "B") : (evenCol ? "R" : "G"),
        };
        var here = at(x, y);
        return channel switch
        {
            "R" => (here, (byte)((at(x - 1, y) + at(x + 1, y) + at(x, y - 1) + at(x, y + 1)) / 4), (byte)((at(x - 1, y - 1) + at(x + 1, y - 1) + at(x - 1, y + 1) + at(x + 1, y + 1)) / 4)),
            "B" => ((byte)((at(x - 1, y - 1) + at(x + 1, y - 1) + at(x - 1, y + 1) + at(x + 1, y + 1)) / 4), (byte)((at(x - 1, y) + at(x + 1, y) + at(x, y - 1) + at(x, y + 1)) / 4), here),
            _ => ((byte)((at(x - 1, y) + at(x + 1, y)) / 2), here, (byte)((at(x, y - 1) + at(x, y + 1)) / 2)),
        };
    }

    private static byte[] Orient(byte[] rgb, int width, int height, string orientation, out int outWidth, out int outHeight)
    {
        if (!string.Equals(orientation, "rotate90", StringComparison.OrdinalIgnoreCase))
        {
            outWidth = width;
            outHeight = height;
            return rgb;
        }
        outWidth = height;
        outHeight = width;
        var rotated = new byte[rgb.Length];
        for (var y = 0; y < height; y++)
        {
            for (var x = 0; x < width; x++)
            {
                var nx = height - 1 - y;
                var ny = x;
                var src = (y * width + x) * 3;
                var dst = (ny * outWidth + nx) * 3;
                rotated[dst] = rgb[src];
                rotated[dst + 1] = rgb[src + 1];
                rotated[dst + 2] = rgb[src + 2];
            }
        }
        return rotated;
    }

    private static byte[] WritePng(byte[] rgb, int width, int height)
    {
        using var stream = new MemoryStream();
        stream.Write(new byte[] { 137, 80, 78, 71, 13, 10, 26, 10 });
        WriteChunk(stream, "IHDR", writer =>
        {
            WriteBe32(writer, (uint)width);
            WriteBe32(writer, (uint)height);
            writer.WriteByte(8);
            writer.WriteByte(2);
            writer.WriteByte(0);
            writer.WriteByte(0);
            writer.WriteByte(0);
        });
        var raw = new byte[(width * 3 + 1) * height];
        for (var y = 0; y < height; y++)
        {
            raw[y * (width * 3 + 1)] = 0;
            Buffer.BlockCopy(rgb, y * width * 3, raw, y * (width * 3 + 1) + 1, width * 3);
        }
        using var compressed = new MemoryStream();
        using (var zlib = new ZLibStream(compressed, CompressionLevel.Fastest, leaveOpen: true))
            zlib.Write(raw);
        WriteChunk(stream, "IDAT", writer => writer.Write(compressed.ToArray()));
        WriteChunk(stream, "IEND", _ => { });
        return stream.ToArray();
    }

    private static void WriteBe32(Stream stream, uint value)
    {
        stream.WriteByte((byte)(value >> 24));
        stream.WriteByte((byte)(value >> 16));
        stream.WriteByte((byte)(value >> 8));
        stream.WriteByte((byte)value);
    }

    private static void WriteChunk(Stream stream, string type, Action<Stream> payload)
    {
        using var body = new MemoryStream();
        var typeBytes = Encoding.ASCII.GetBytes(type);
        payload(body);
        var data = body.ToArray();
        WriteBe32(stream, (uint)data.Length);
        stream.Write(typeBytes);
        stream.Write(data);
        WriteBe32(stream, Crc(typeBytes, data));
    }

    private static uint Crc(byte[] type, byte[] data)
    {
        var crc = 0xFFFFFFFFu;
        void Feed(byte value)
        {
            crc ^= value;
            for (var i = 0; i < 8; i++)
                crc = (crc & 1) != 0 ? (crc >> 1) ^ 0xEDB88320u : crc >> 1;
        }
        foreach (var value in type) Feed(value);
        foreach (var value in data) Feed(value);
        return ~crc;
    }
}
