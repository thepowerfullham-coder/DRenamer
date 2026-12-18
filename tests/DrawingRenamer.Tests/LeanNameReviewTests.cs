namespace DrawingRenamer.Tests;

public sealed class LeanNameReviewTests
{
    [Fact]
    public void SameFieldAndTwoLiteralReadingsAreRequiredAndCropDoesNotMoveTheOtherEdges()
    {
        var raster = Field();
        var original = Reading("М1 Главный корпус", .9);
        var direct = Reading("Главный корпус", .66);
        var mismatched = new LeanNameReview(null);
        Assert.Null(mismatched.Prepare(Area.Full, original, new(new(.02, 0, .98, 1), raster, direct), default));
        Assert.Null(mismatched.Prepare(Area.Full, original, new(Area.Full, raster, Reading("Главный Корпус", .66)), default));
        Assert.Null(mismatched.Prepare(Area.Full, direct, new(Area.Full, raster, direct), default));
        Assert.Null(mismatched.Prepare(Area.Full, original, new(Area.Full, raster, Reading(direct.Raw, .01)), default));

        var planner = new LeanNameReview(null);
        var plan = planner.Prepare(Area.Full, original, new(Area.Full, raster, direct), default);
        Assert.NotNull(plan);
        var attempts = 0;
        OcrReading Read(Raster crop, CancellationToken t)
        {
            attempts++;
            Assert.Equal(raster.Height, crop.Height);
            Assert.True(crop.Width < raster.Width);
            for (var y = 0; y < crop.Height; y++)
                Assert.True(crop.Pixels.AsSpan(y * crop.Width * 4, crop.Width * 4)
                    .SequenceEqual(raster.Pixels.AsSpan(y * raster.Width * 4, crop.Width * 4)));
            return Reading("Главный корпус", .91);
        }
        var result = planner.Review(1, plan, Read, default);
        Assert.Equal(direct, result);
        Assert.Null(planner.Review(1, plan, Read, default));
        Assert.Equal(1, attempts);
    }

    [Fact]
    public void AlignedSuffixOrAnotherPrintedRowOrNoActualGutterCannotBeCropped()
    {
        Assert.NotNull(LeanNameReview.FindRightCut(Field(), default));
        Assert.Null(LeanNameReview.FindRightCut(Field(aligned: true), default));
        Assert.Null(LeanNameReview.FindRightCut(Field(realPrefix: true), default));
        Assert.Null(LeanNameReview.FindRightCut(Field(twoRows: true), default));
        Assert.Null(LeanNameReview.FindRightCut(Field(bridge: true), default));
        Assert.False(LeanNameReview.HasLiteralSuffix("CКорпус", "Корпус"));
        Assert.False(LeanNameReview.HasLiteralSuffix("Корпус 1", "Корпус"));
    }

    [Fact]
    public void RereadDoesNotSubstituteOneCharacterOrIncreaseConfidence()
    {
        var earlier = Reading("М1 Главный корпус", .93);
        var direct = Reading("Главный корпус", .72);
        var planner = new LeanNameReview(null);
        var input = planner.Prepare(Area.Full, earlier, new(Area.Full, Field(), direct), default);
        Assert.NotNull(input);
        Assert.Null(planner.Review(1, input, (_, _) => Reading("Главный Kopпyc", .99), default));
        var second = new LeanNameReview(null);
        Assert.Null(second.Review(1, input, (_, _) => Reading(direct.Raw, .73), default));
        Assert.Throws<OperationCanceledException>(() => new LeanNameReview(null).Prepare(Area.Full, earlier,
            new(Area.Full, Field(), direct), new CancellationToken(true)));
    }

    [Fact]
    public void TheLaunchProfileOptInLeavesNormalSettingsAndGpuSelectionIntact()
    {
        var ordinary = MainViewModel.Recognition(true, "rus", true, "existing-adapter", faded: true, lean: false);
        var preview = MainViewModel.Recognition(true, "rus", true, "existing-adapter", faded: true, lean: true);
        Assert.True(ordinary.AdaptiveOcr);
        Assert.False(ordinary.AdaptiveLeanReview);
        Assert.False(preview.AdaptiveOcr);
        Assert.False(preview.AdaptiveTokenReview);
        Assert.True(preview.AdaptiveLeanReview);
        Assert.True(preview.UseGpu);
        Assert.Equal(ordinary.GpuAdapterName, preview.GpuAdapterName);
        Assert.Equal(ordinary.Languages, preview.Languages);
        Assert.Equal("rus", MainViewModel.ProfileDefaults(lean: false).Languages);
        Assert.Equal("rus+eng", MainViewModel.ProfileDefaults(lean: true).Languages);
        Assert.True(MainViewModel.SelectLeanProfile(null, packaged: true));
        Assert.True(MainViewModel.SelectLeanProfile("1", packaged: false));
        Assert.False(MainViewModel.SelectLeanProfile(null, packaged: false));
    }

    [Fact]
    public void OfficialBundleNeverReturnsMissingOrCorruptWeights()
    {
        var folder = Directory.CreateTempSubdirectory("dr-lean-unverified-bundle-");
        var bad = Path.Combine(folder.FullName, "eslav_PP-OCRv5_rec_mobile.onnx");
        try
        {
            Assert.Throws<InvalidDataException>(() => OfficialPaddleV5.LoadFrom(folder.FullName, "eslav"));
            File.WriteAllBytes(bad, new byte[1_000_000]);
            Assert.Throws<InvalidDataException>(() => OfficialPaddleV5.LoadFrom(folder.FullName, "eslav"));
        }
        finally
        {
            File.Delete(bad);
            folder.Delete();
        }
    }

    private static OcrReading Reading(string value, double score) => new(value, score, score, value);

    private static Raster Field(bool aligned = false, bool twoRows = false, bool bridge = false, bool realPrefix = false)
    {
        var r = new Raster(400, 110, Enumerable.Repeat((byte)255, 400 * 110 * 4).ToArray());
        for (var x = 89; x < 309; x += 17)
            Fill(x, 47, x + 7, 73);
        Fill(388, aligned ? 67 : 17, 394, aligned ? 76 : 29);
        // Keep a small detached left stroke byte-for-byte; the crop never reaches it.
        Fill(5, 11, 8, 17);
        if (realPrefix) Fill(17, 58, 24, 72);
        if (twoRows) Fill(147, 23, 189, 36);
        if (bridge) Fill(308, 23, 388, 24);
        return r;
        void Fill(int left, int top, int right, int bottom)
        {
            for (var y = top; y < bottom; y++)
            for (var x = left; x < right; x++)
                r.Pixels.AsSpan((y * r.Width + x) * 4, 3).Fill(0);
        }
    }
}
