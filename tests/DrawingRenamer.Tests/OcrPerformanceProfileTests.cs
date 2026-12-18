using DrawingRenamer;

namespace DrawingRenamer.Tests;

public sealed class OcrPerformanceProfileTests
{
    [Fact]
    public void NamedWorkRecordsOnlyNestedOnnxAttempts()
    {
        var p = new OcrPerformanceProfile();
        using (p.Activate())
        {
            using (OcrPerformanceProfile.Measure("OnnxRun", 512)) { }
            using (OcrPerformanceProfile.MeasureWork("FocusedRecovery"))
            {
                using (OcrPerformanceProfile.MeasureWork("TokenEvidence"))
                using (OcrPerformanceProfile.Measure("OnnxRun", 320)) { }
                using (OcrPerformanceProfile.Measure("OnnxRun", 320)) { }
            }
            using (OcrPerformanceProfile.MeasureWork("FocusedRecovery")) { }
        }
        var focus = p.WorkSummary("FocusedRecovery");
        var tokens = p.WorkSummary("TokenEvidence");
        Assert.Equal(2, focus.Calls);
        Assert.Equal(2, focus.OnnxCalls);
        Assert.Equal(1, tokens.Calls);
        Assert.Equal(1, tokens.OnnxCalls);
        Assert.Equal(3, p.OnnxCalls);
        Assert.Equal(new[] { (320, 2), (512, 1) }, p.OnnxInputWidthCounts.ToArray());
        Assert.Equal(default, p.WorkSummary("Unobserved"));
    }

    [Fact]
    public void InactiveNestedAndCancelledScopesCannotManufactureOnnxWork()
    {
        var outer = new OcrPerformanceProfile();
        var inner = new OcrPerformanceProfile();
        using (OcrPerformanceProfile.MeasureWork("FocusedRecovery"))
        using (OcrPerformanceProfile.Measure("OnnxRun", 320)) { }
        using (outer.Activate())
        {
            Assert.Throws<OperationCanceledException>((Action)(() =>
            {
                using var scope = OcrPerformanceProfile.MeasureWork("FocusedRecovery");
                using (inner.Activate())
                using (OcrPerformanceProfile.MeasureWork("TokenEvidence"))
                using (OcrPerformanceProfile.Measure("OnnxRun", 320)) { }
                throw new OperationCanceledException();
            }));
        }
        Assert.Equal(1, outer.WorkSummary("FocusedRecovery").Calls);
        Assert.Equal(0, outer.WorkSummary("FocusedRecovery").OnnxCalls);
        Assert.Equal(0, outer.OnnxCalls);
        Assert.Equal(default, outer.WorkSummary("TokenEvidence"));
        Assert.Equal(1, inner.WorkSummary("TokenEvidence").OnnxCalls);
    }
}
