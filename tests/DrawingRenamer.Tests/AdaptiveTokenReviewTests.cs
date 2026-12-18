using System.Text.Json;

namespace DrawingRenamer.Tests;

public sealed class AdaptiveTokenReviewTests
{
    [Fact]
    public void AmpleMeanDoesNotOverrideAmbiguityInAnOtherwiseFaintRecoveredField()
    {
        var weak = new OcrTokenEvidence(6, 1, .03, false);
        var strong = new OcrTokenEvidence(6, 0, .72, false);
        var left = new OcrReading("AB.801", .94, .94, "AB.801", strong);
        var right = new OcrReading("AB.801", .98, .98, "AB.801", weak);

        Assert.Equal(RecoveryDecision.Recovered,
            AdaptiveFieldRecovery.Decide(OcrReading.Empty, left, right, true).Decision);
        var withheld = AdaptiveFieldRecovery.Decide(OcrReading.Empty, left, right, true, requireTokens: true);
        Assert.Equal(RecoveryDecision.TokenUncertain, withheld.Decision);
        Assert.Empty(withheld.Reading.Text);
        Assert.Equal(RecoveryDecision.Recovered,
            AdaptiveFieldRecovery.Decide(OcrReading.Empty, left, right with { Tokens = strong }, true,
                requireTokens: true).Decision);

        // A partly unread line cannot silently become proof of a complete field.
        var source = NominalSource();
        var incomplete = OcrTokenEvidence.Collect([source.Line, new OcrLineReading("", 0)]);
        Assert.True(incomplete.Incomplete);
        Assert.Null(incomplete.Source);
    }

    [Fact]
    public void AFocusAttemptConsumesTheSameDocumentKeyWithoutAFadedRereadOrTextMutation()
    {
        var source = NominalSource();
        var baseline = new OcrReading(source.Line.Text, .96, .96, source.Line.Text,
            OcrTokenEvidence.Collect([source.Line], source.Raster));
        Assert.True(baseline.Tokens!.Uncertain);
        var strongAnchored = new OcrTokenEvidence(3, 0, .9, false);
        var alternate = new OcrReading("A01", .99, .99, "A01", strongAnchored);
        var neverCalled = new Raster(1, 1, new byte[4]);
        using var fixture = new TestLogFolder();
        var recovery = new AdaptiveFieldRecovery(fixture.Log, reviewTokens: true);
        var profile = new OcrPerformanceProfile();
        using var sample = profile.Activate();
        int reads = 0, renders = 0;
        OcrReading Read(Raster raster, CancellationToken t)
        {
            reads++;
            Assert.True(raster.Width < source.Raster.Width);
            return alternate;
        }

        Assert.Equal(FocusDecision.Conflict, recovery.TryFocus(1, 0, Area.Full, baseline, Read, default, RecoveryAlphabet.English));
        Assert.Equal(FocusDecision.Skipped, recovery.TryFocus(1, 0, Area.Full, baseline, Read, default, RecoveryAlphabet.English));
        var retained = recovery.TryRead(1, 0, Area.Full, true, baseline with { Confidence = .60 },
            _ => { renders++; return neverCalled; }, (_, _) => OcrReading.Empty, default);
        Assert.Equal(RecoveryDecision.Retained, retained.Decision);
        Assert.Equal(baseline.Text, retained.Reading.Text);
        Assert.Equal(1, reads);
        Assert.Equal(0, renders);
        var work = profile.WorkSummary("FocusedRecovery");
        Assert.Equal(1, work.Calls);
        Assert.Equal(0, work.OnnxCalls); // mock callback, no native call
        var entry = Assert.Single(File.ReadLines(fixture.Log.FilePath));
        using var parsed = JsonDocument.Parse(entry);
        var message = parsed.RootElement.GetProperty("Message").GetString();
        Assert.Contains("CropPx=", message);
        Assert.DoesNotContain("A01", message);
        Assert.DoesNotContain(baseline.Text, message);

        // Reverse ordering: a legacy optional read cannot be followed by a focus on the same source key.
        var second = new AdaptiveFieldRecovery(null, reviewTokens: true);
        var prior = second.TryRead(1, 0, Area.Full, true, baseline with { Confidence = .60 },
            _ => { renders++; return neverCalled; }, (_, _) => OcrReading.Empty, default);
        Assert.Equal(RecoveryDecision.Retained, prior.Decision);
        Assert.Equal(FocusDecision.Skipped, second.TryFocus(1, 0, Area.Full, baseline, Read, default, RecoveryAlphabet.English));
        Assert.Equal(1, reads);
        Assert.Equal(1, renders);
    }

    [Fact]
    public void FocusUsesActualRivalAndChecksTheFullCopiedMarginForInk()
    {
        var source = NominalSource();
        var request = FocusedOcr.TryCreate(source, source.Line.Text, default);
        Assert.NotNull(request);
        Assert.Equal("0", request!.Rival);
        var stable = new OcrTokenEvidence(3, 0, .9, false);
        var same = new OcrReading("AO1", .99, .99, "AO1", stable);
        Assert.Equal(FocusDecision.SameObservation, FocusedOcr.Compare(request, same));
        Assert.Equal(FocusDecision.Conflict, FocusedOcr.Compare(request, same with { Raw = "A01" }));
        Assert.Equal(FocusDecision.Unconfirmed, FocusedOcr.Compare(request, same with { Raw = "A51" }));
        Assert.Equal(FocusDecision.Unconfirmed, FocusedOcr.Compare(request, same with { Raw = "BO1" }));

        for (var x = 24; x < 32; x++)
            source.Raster.Pixels.AsSpan((6 * source.Raster.Width + x) * 4, 3).Fill(0);
        // The extra stroke is outside the detected band but inside the proposed crop.
        Assert.Null(FocusedOcr.TryCreate(source, source.Line.Text, default));
        Assert.Throws<OperationCanceledException>(() =>
            FocusedOcr.TryCreate(source, source.Line.Text, new CancellationToken(true)));
    }

    [Fact]
    public void StrictFocusedReadNeverInvokesModelOnMultiplePhysicalBands()
    {
        var bytes = Enumerable.Repeat((byte)255, 160 * 60 * 4).ToArray();
        for (int y = 4; y < 54; y++)
        {
            if (y is >= 12 and < 42) continue;
            for (int x = 20; x < 120; x++)
                bytes.AsSpan((y * 160 + x) * 4, 3).Fill(0);
        }
        var profile = new OcrPerformanceProfile();
        using var sample = profile.Activate();
        var result = new PpOcrReader("eng").Observe(new(160, 60, bytes), 0, default,
            isDesignation: true, recoveryPass: true, captureTokens: true, requireSingleBand: true);
        Assert.Empty(result.Raw);
        Assert.Equal(0, profile.OnnxCalls);
    }

    [Fact]
    public void RealPdfCoreEntryPointPreservesScanWordsAndManualReviewWithTheDiagnosticOptIn()
    {
        var path = Path.Combine(AppContext.BaseDirectory, "scan-form1.pdf");
        var analyzer = new DrawingAnalyzer();
        var plain = analyzer.Analyze(path, new(), default);
        var observed = analyzer.Analyze(path, new() { AdaptiveTokenReview = true }, default);
        var a = Assert.Single(plain.Candidates);
        var b = Assert.Single(observed.Candidates);
        Assert.Equal(RecognitionStatus.Review, plain.Status);
        Assert.Equal(plain.Status, observed.Status);
        Assert.Equal((a.Designation, a.Name, a.Regions, a.OcrConfidence, a.Verified),
            (b.Designation, b.Name, b.Regions, b.OcrConfidence, b.Verified));
        Assert.Equal(RenameService.Hash(path), observed.SourceHash);
        Assert.Equal(plain.PageTurns!.OrderBy(p => p.Key), observed.PageTurns!.OrderBy(p => p.Key));
    }

    [Fact]
    public void TokenWarningsFollowOnlySelectedFieldAndDoNotModifyLegacyAssemblyText()
    {
        var candidate = new Candidate("ТТ.222 СВ", "Сборочный чертеж", 1, 0, new(Area.Full, Area.Full), "OCR", .91)
            { DesignationTokenUncertain = true, DesignationFromOcr = true };
        var alternate = candidate with { Designation = "Б.28", Name = "Кожух", DesignationTokenUncertain = false,
            NameTokenUncertain = true };
        Assert.True(DrawingAnalyzer.WithEvidence(candidate, alternate, name: true, adaptive: false).DesignationTokenUncertain);
        Assert.False(DrawingAnalyzer.WithEvidence(candidate, alternate, name: false, adaptive: false).AdaptiveTokenReview);
        Assert.Equal(DrawingAnalyzer.CorrectAssemblySuffix(candidate with { DesignationTokenUncertain = false }).Designation,
            DrawingAnalyzer.CorrectAssemblySuffix(candidate).Designation);
        var row = new DocumentRow("unused-synthetic.pdf");
        row.Use(candidate);
        Assert.Contains("сомнительные символы", row.Diagnostic);
        Assert.False(row.Confirmed);
    }

    private static OcrFocusSource NominalSource()
    {
        var bytes = Enumerable.Repeat((byte)255, 128 * 36 * 4).ToArray();
        var tokens = "XAO1Z".Select((c, i) =>
        {
            var frame = 2 + i * 2;
            for (var y = 10; y < 24; y++)
            for (var x = frame * 8; x < frame * 8 + 8; x++)
                bytes.AsSpan((y * 128 + x) * 4, 3).Fill(0);
            var first = i == 2 ? new CtcFrameEvidence(frame, 3, .50f, 6, "0", .48f) :
                new CtcFrameEvidence(frame, i + 1, .99f, 0, "", .01f);
            return new CtcToken(c.ToString(), frame, frame + 1, first, first, i == 2 ? first : null);
        }).ToArray();
        return new(new(128, 36, bytes), new("XAO1Z", .96, tokens, 16,
            new(true, 128, 12, 110, 128, 120, 8, 0, 1), 8, 28));
    }

    private sealed class TestLogFolder : IDisposable
    {
        private readonly DirectoryInfo folder = Directory.CreateTempSubdirectory("dr-adaptive-token-test-");
        public DiagnosticLog Log => log ??= new DiagnosticLog(folder.FullName);
        private DiagnosticLog? log;
        public void Dispose()
        {
            if (log is not null) File.Delete(log.FilePath);
            folder.Delete();
        }
    }
}
