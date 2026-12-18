namespace DrawingRenamer.Tests;

public sealed class OpticalStampReviewTests
{
    [Fact]
    public void RepeatedDigitAlignmentOnlyAdmitsLiteralObservedInsertions()
    {
        const string baseline = "MX1140XY";
        const string observed = "MX11.140XY";
        Assert.True(OpticalStampReview.OnlyObservedInsertions(baseline, observed));
        Assert.False(OpticalStampReview.OnlyObservedInsertions(baseline, "MX11.140XZ")); // replaced glyph
        Assert.False(OpticalStampReview.OnlyObservedInsertions(baseline, "МX11.140XY")); // different script
        Assert.False(OpticalStampReview.OnlyObservedInsertions(baseline, "MX-11.140XY")); // unapproved addition
        Assert.False(OpticalStampReview.OnlyObservedInsertions(baseline, "MX11.14090XY")); // unrelated digits
        Assert.False(OpticalStampReview.OnlyObservedInsertions(baseline, "." + observed));
        Assert.Null(OpticalStampReview.AdmitDesignation(baseline, Reading(observed), Reading("MX11.140XZ")));
        Assert.Equal(observed, OpticalStampReview.AdmitDesignation(baseline, Reading(observed), Reading(observed))?.Raw);
    }

    [Fact]
    public void FormFourMayBeAProvenDividedAlternateButNeverThePrimary()
    {
        var main = new LocatedTitle(TitleTemplate.Defaults[4], new(.10, .83, .85, .14), 0, true);
        var alternate = new LocatedTitle(TitleTemplate.Defaults[3], new(.16, .58, .52, .18), 3, true);
        Assert.Equal(main, OpticalStampReview.Primary([main]));
        Assert.Null(OpticalStampReview.Primary([main with { Template = TitleTemplate.Defaults[3] }]));
        var d = alternate.Regions.Designation.Rotate(alternate.Turn);
        var n = alternate.Regions.Name.Rotate(alternate.Turn);
        Segment Divider(double x) => new(new PointD(x, d.Y).Rotate(-alternate.Turn),
            new PointD(x, n.Bottom).Rotate(-alternate.Turn));
        Segment[] lines = [Divider(n.X + n.Width * .3), Divider(n.X + n.Width * .7)];
        Assert.False(OpticalStampReview.IsRotatedGrid(alternate, main, [lines[0]], default));
        Assert.True(OpticalStampReview.IsRotatedGrid(alternate, main, lines, default));
        Assert.False(OpticalStampReview.IsRotatedGrid(alternate with { Template = alternate.Template with { Name = "manual" } },
            main, lines, default));

        var scanned = new Candidate("X", "Y", 1, alternate.Turn, alternate.Regions, "OCR", .91) { Template = alternate.Template };
        Assert.True(OpticalStampReview.MatchesGrid(alternate, scanned));
        Assert.False(OpticalStampReview.MatchesGrid(alternate, scanned with { Verified = true, Method = "PDF" }));
        Assert.False(OpticalStampReview.MatchesGrid(alternate, scanned with { Turn = 0 }));
    }

    [Fact]
    public void APageDisambiguatedForOcrCannotSchedulePhysicalEdits()
    {
        var path = Path.Combine(AppContext.BaseDirectory, "scan-form1.pdf");
        var c = new Candidate("A1", "Корпус", 1, 0, new(Area.Full, Area.Full), "OCR", .91)
            { PreviewOnlyGeometry = true };
        var result = new RecognitionResult(RecognitionStatus.Review, 1, [c], "")
            { SourceHash = RenameService.Hash(path), StampReviewOnlyPages = new HashSet<int> { 1 } };
        var view = new MainViewModel(Path.Combine(Path.GetTempPath(), "unused-phase3-settings.json"));
        var prepared = view.PrepareScanPages(path, result, new HashSet<int>(), new Dictionary<int, int> { [1] = 2 }, default);
        Assert.Empty(prepared.Edits);
        Assert.Contains("ориентацию", prepared.Message);
        var row = new DocumentRow(path);
        row.Apply(result);
        row.PageRotations[1] = 2;
        row.Apply(result);
        Assert.Equal(2, row.PageRotations[1]);
        Assert.False(row.Confirmed);
    }

    private static OcrReading Reading(string raw) => new(raw, .93, .93, raw);
}
