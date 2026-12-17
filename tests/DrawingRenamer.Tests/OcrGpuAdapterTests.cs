namespace DrawingRenamer.Tests;

public sealed class OcrGpuAdapterTests
{
    [Fact]
    public void AdapterSelectionUsesCurrentDxgiIndexAndRejectsRemovedOrAmbiguousNames()
    {
        OcrGpuAdapter[] adapters = [new(0, "Vega 8"), new(2, "GeForce GTX 1650"), new(3, "Duplicate"), new(4, "Duplicate")];
        Assert.Equal(2, OcrGpuAdapters.FindUnique(adapters, "geforce gtx 1650")!.DxgiIndex);
        Assert.Null(OcrGpuAdapters.FindUnique(adapters, "Duplicate"));
        Assert.Null(OcrGpuAdapters.FindUnique(adapters, "Removed GPU"));
        Assert.Null(OcrGpuAdapters.FindUnique(adapters, ""));
        Assert.Null(OcrGpuAdapters.FindUnique(adapters, null));
    }
}
