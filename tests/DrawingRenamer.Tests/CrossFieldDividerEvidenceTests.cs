namespace DrawingRenamer;

public sealed class CrossFieldDividerEvidenceTests
{
    private static readonly FieldRegions Fields = new(new(.27, .50, .29, .08), new(.27, .58, .20, .12));

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void TwoPhysicalDividersCoverBothCellsAtAnyQuarterTurn(int turn)
    {
        Segment[] upright = [Vertical(.32), Vertical(.42)];
        var segments = upright.Select(s => s.Rotate(-turn)).ToArray();
        var fields = new FieldRegions(Fields.Designation.Rotate(-turn), Fields.Name.Rotate(-turn));

        Assert.True(CrossFieldDividerEvidence.HasPairedDividers(segments, fields, turn, default));
    }

    [Fact]
    public void HorizontalUnderlinesAndNameCellEdgesAreNotSharedDividers()
    {
        Segment[] lines =
        [
            new(new(.26, .53), new(.57, .53)),
            new(new(.26, .63), new(.57, .63)),
            Vertical(.273), Vertical(.468), Vertical(.50)
        ];

        Assert.False(CrossFieldDividerEvidence.HasPairedDividers(lines, Fields, 0, default));
    }

    [Fact]
    public void AdjacentPixelsOfOneThickDividerDoNotFormAPair()
    {
        Segment[] lines = [Vertical(.33), Vertical(.331), Vertical(.3325), Vertical(.333)];

        Assert.False(CrossFieldDividerEvidence.HasPairedDividers(lines, Fields, 0, default));
    }

    [Fact]
    public void ShortStrokesAndDisconnectedAlignedSegmentsAreNotContinuousAcrossTheCells()
    {
        Segment[] lines =
        [
            Vertical(.33),
            new(new(.41, .49), new(.41, .565)),
            new(new(.41, .595), new(.41, .72)),
            new(new(.37, .52), new(.37, .65)),
            new(new(.35, .39), new(.45, .74))
        ];

        Assert.False(CrossFieldDividerEvidence.HasPairedDividers(lines, Fields, 0, default));
    }

    [Fact]
    public void UnrelatedCellsAndInvalidCoordinatesFailClosed()
    {
        Segment[] lines = [Vertical(.32), Vertical(.42)];

        Assert.False(CrossFieldDividerEvidence.HasPairedDividers(lines, new(Fields.Designation, default), 0, default));
        Assert.False(CrossFieldDividerEvidence.HasPairedDividers(lines,
            Fields with { Name = new(.27, .63, .20, .10) }, 0, default));
        Assert.False(CrossFieldDividerEvidence.HasPairedDividers(lines,
            Fields with { Name = new(.59, .58, .20, .12) }, 0, default));
        Assert.False(CrossFieldDividerEvidence.HasPairedDividers(lines,
            Fields with { Name = new(.28, .58, double.NaN, .12) }, 0, default));
        Assert.False(CrossFieldDividerEvidence.HasPairedDividers(lines, Fields, 4, default));
    }

    [Fact]
    public void HonorsCancellationBeforeConsideringEvidence()
    {
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        Assert.Throws<OperationCanceledException>(() =>
            CrossFieldDividerEvidence.HasPairedDividers([Vertical(.32), Vertical(.42)], Fields, 0, cts.Token));
    }

    private static Segment Vertical(double x) => new(new(x, .48), new(x, .74));
}
