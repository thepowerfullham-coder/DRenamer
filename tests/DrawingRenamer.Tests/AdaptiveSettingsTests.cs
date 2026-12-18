namespace DrawingRenamer.Tests;

public sealed class AdaptiveSettingsTests
{
    [Fact]
    public void ToggleDefaultsOffAndRoundTripsInExistingSettings()
    {
        var path = Path.Combine(Path.GetTempPath(), "adaptive-settings-" + Guid.NewGuid().ToString("N") + ".json");
        try
        {
            File.WriteAllText(path, "{\"UseGpu\":true,\"Languages\":\"rus\"}");
            var old = AppSettingsStore.Load(path);
            Assert.False(old.AdaptiveOcr);
            Assert.True(old.UseGpu);
            AppSettingsStore.Save(path, old with { AdaptiveOcr = true });
            Assert.Equal(old with { AdaptiveOcr = true }, AppSettingsStore.Load(path));
        }
        finally { File.Delete(path); }
    }

}
