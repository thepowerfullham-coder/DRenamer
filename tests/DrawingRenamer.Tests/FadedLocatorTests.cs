using System.Security.Cryptography;

namespace DrawingRenamer.Tests;

public sealed class FadedLocatorTests
{
    private static readonly TitleTemplate[] Templates = [TitleTemplate.Defaults[0]];

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public void FadedRulesRecoverSameOriginalPageCellsAsDarkRules(int rotation)
    {
        var dark = Draw(35, true).Orient(rotation);
        var faded = Draw(209, true).Orient(rotation);
        var before = SHA256.HashData(faded.Pixels);
        var (w, h) = rotation == 0 ? (595d, 842d) : (842d, 595d);
        var upright = (4 - rotation) % 4;

        var reference = Assert.Single(ScanTitleLocator.Find(dark, w, h, Templates,
            t => dark.Orient(t), default), stamp => stamp.Turn == upright && stamp.Template == Templates[0]);
        Assert.Empty(ScanTitleLocator.Find(faded, w, h, Templates, t => faded.Orient(t), default));
        var match = Assert.Single(ScanTitleLocator.FindFaded(faded, w, h, Templates,
            t => faded.Orient(t), default), stamp => stamp.Turn == upright && stamp.Template == Templates[0]);

        Assert.Equal(reference.Regions, match.Regions);
        Assert.Equal(reference.NameLines.ToArray(), match.NameLines.ToArray());
        Assert.Equal(before, SHA256.HashData(faded.Pixels));
    }

    [Fact]
    public void BorderAndFadedTextWithoutStampRulesAreNotAStamp()
    {
        var raster = Draw(209, false);
        Assert.Empty(ScanTitleLocator.FindFaded(raster, 595, 842, Templates, t => raster.Orient(t), default));
    }

    [Fact]
    public void RepeatedTableRowsInsideAnOtherwiseMatchingStampAreRejected()
    {
        var raster = Draw(209, true);
        for (int y = 1001; y < 1088; y += 14)
        for (int yy = y; yy < y + 2; yy++)
        for (int x = 334; x < 612; x++)
            raster.Pixels.AsSpan((yy * raster.Width + x) * 4, 3).Fill(209);
        Assert.Empty(ScanTitleLocator.FindFaded(raster, 595, 842, Templates, t => raster.Orient(t), default));
    }

    [Fact]
    public void NoRemainingDocumentTimeCannotYieldPartialGeometry()
    {
        var raster = Draw(209, true);
        Assert.Empty(ScanTitleLocator.FindFaded(raster, 595, 842, Templates,
            t => raster.Orient(t), default, TimeSpan.Zero));
    }

    [Fact]
    public void FlatPageSkipsRefinementAndCallerCanCancel()
    {
        var flat = new Raster(256, 256, new byte[256 * 256 * 4]);
        Array.Fill(flat.Pixels, (byte)230);
        static Raster Unexpected(int _) => throw new InvalidOperationException("Flat paper has no stamp.");
        Assert.Empty(ScanTitleLocator.FindFaded(flat, 595, 842, Templates, Unexpected, default));
        Assert.Throws<OperationCanceledException>(() =>
            ScanTitleLocator.FindFaded(flat, 595, 842, Templates, Unexpected, new CancellationToken(true)).ToArray());
    }

    // Synthetic form 1, same geometry on every call; only ink brightness differs.
    private static Raster Draw(byte gray, bool rules)
    {
        const int width = 825, height = 1170;
        var pixels = new byte[width * height * 4];
        Array.Fill(pixels, (byte)246);
        Ink(79, 934, 806, 936);
        Ink(79, 1148, 806, 1151);
        Ink(79, 934, 82, 1151);
        Ink(804, 934, 807, 1151);
        if (rules)
        {
            Ink(334, 934, 337, 1151);
            Ink(334, 993, 806, 996);
            Ink(609, 993, 612, 1151);
            Ink(609, 1071, 806, 1074);
            Ink(334, 1091, 612, 1094);
        }
        // Sparse glyph silhouettes in the two measured fields, not another horizontal rule.
        for (int x = 390; x < 565; x += 11) Ink(x, 950, x + 5, 969);
        for (int x = 369; x < 475; x += 10) Ink(x, 1005, x + 4, 1026);
        return new Raster(width, height, pixels);

        void Ink(int left, int top, int right, int bottom)
        {
            for (var y = top; y < bottom; y++)
            for (var x = left; x < right; x++)
                pixels.AsSpan(4 * (y * width + x), 3).Fill(gray);
        }
    }
}
