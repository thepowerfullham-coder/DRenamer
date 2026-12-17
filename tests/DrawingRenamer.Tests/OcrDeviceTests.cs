namespace DrawingRenamer.Tests;

public sealed class OcrDeviceTests
{
    [Fact]
    public void MissingSettingKeepsCpu()
    {
        var path = Path.GetTempFileName();
        try
        {
            File.WriteAllText(path, """{"Languages":"rus","OcrEnabled":true}""");
            Assert.False(AppSettingsStore.Load(path).UseGpu);
            Assert.False(new RecognitionOptions().UseGpu);
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void LinuxGpuRequestFallsBackToTheSameCpuOutput()
    {
        // Linux smoke uses ONNX Runtime's matching CPU native library.
        if (OperatingSystem.IsWindows() ||
            !File.Exists(Path.Combine(AppContext.BaseDirectory, "libonnxruntime.so"))) return;

        var bytes = Enumerable.Repeat(byte.MaxValue, 32 * 24 * 4).ToArray();
        for (var y = 6; y < 19; y++)
        for (var x = 4; x < 20; x++)
            if (x is 5 or 18 || y is 6 or 12 or 18)
                Array.Fill(bytes, (byte)0, (y * 32 + x) * 4, 3);

        var raster = new Raster(32, 24, bytes);
        var cpu = new PpOcrReader("rus");
        var gpu = new PpOcrReader("rus", useGpu: true);
        var expected = cpu.Read(raster, 0, default);
        Assert.Equal(expected, gpu.Read(raster, 0, default));
        Assert.False(cpu.FellBackToCpu);
        Assert.True(gpu.FellBackToCpu);
    }
}
