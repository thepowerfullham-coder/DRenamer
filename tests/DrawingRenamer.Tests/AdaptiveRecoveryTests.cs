namespace DrawingRenamer.Tests;

public sealed class AdaptiveRecoveryTests
{
    static OcrReading Reading(string raw, double conf = .90, string? display = null) =>
        new(display ?? raw, conf, conf, raw);

    [Theory]
    [InlineData("О", "0")]
    [InlineData("В", "8")]
    [InlineData("З", "3")]
    [InlineData("Б", "6")]
    [InlineData("С", "C")]
    [InlineData("Р", "P")]
    [InlineData("Н", "H")]
    [InlineData("И", "N")]
    [InlineData("I", "1")]
    [InlineData("l", "1")]
    public void NormalizedLookalikesAreNotVisualAgreement(string left, string right)
    {
        var retained = Reading("X." + left, .40, "X.0");
        var decision = AdaptiveFieldRecovery.Decide(retained, Reading("X." + right, .99, "X.0"), Reading("X." + right, 1, "X.0"), true);
        Assert.Equal(RecoveryDecision.Conflict, decision.Decision);
        Assert.Equal(retained, decision.Reading);
    }

    [Fact]
    public void TwoDistinctViewsCanFillAnEmptyFieldButNotCompleteAnAmbiguousCode()
    {
        Assert.Equal(RecoveryDecision.Recovered,
            AdaptiveFieldRecovery.Decide(OcrReading.Empty, Reading("АБ.21"), Reading("АБ.21"), true).Decision);
        foreach (var value in new[] { "АБ.О1", "?", "_", "АБ", "\uFFFD1" })
            Assert.Equal(RecoveryDecision.Retained,
                AdaptiveFieldRecovery.Decide(OcrReading.Empty, Reading(value), Reading(value), true).Decision);
        Assert.Equal(RecoveryDecision.Retained,
            AdaptiveFieldRecovery.Decide(OcrReading.Empty, Reading("АБ.21"), Reading("АБ.21", .3), true).Decision);
        Assert.Equal(RecoveryDecision.Conflict,
            AdaptiveFieldRecovery.Decide(OcrReading.Empty, Reading("АБ.21"), Reading("АБ21"), true).Decision);
        var literal = AdaptiveFieldRecovery.Decide(OcrReading.Empty, Reading("AC.12", .9, "АС.12"), Reading("AC.12", .9, "АС.12"), true);
        Assert.Equal("AC.12", literal.Reading.Text); // do not manufacture Cyrillic from Latin
    }

    [Theory]
    [InlineData("КК BM 01.02")]
    [InlineData("KK BM 01.02")]
    [InlineData("TУ-18.03-02")]
    [InlineData("PK.081.303")]
    [InlineData("РС.081.303")]
    public void TwoCyrillicModelPassesCannotEstablishScriptForLookalikeCodes(string code)
    {
        var same = Reading(code);
        var decision = AdaptiveFieldRecovery.Decide(OcrReading.Empty, same, same, true, RecoveryAlphabet.Bilingual);
        Assert.Equal(RecoveryDecision.Conflict, decision.Decision);
        Assert.Empty(decision.Reading.Text);
    }

    [Fact]
    public void BlankHighContrastAndIdenticalViewsAreNotEvidence()
    {
        static Raster Image(byte[] levels) => new(10, 10, Enumerable.Range(0, 100)
            .SelectMany(i => new byte[] { levels[i % levels.Length], levels[i % levels.Length], levels[i % levels.Length], 255 }).ToArray());
        Assert.Null(AdaptiveFieldRecovery.MakeViews(Image([245]), default));
        Assert.Null(AdaptiveFieldRecovery.MakeViews(Image([0, 248]), default));
        Assert.Null(AdaptiveFieldRecovery.MakeViews(Image([225, 250]), default));
        Assert.Null(AdaptiveFieldRecovery.MakeViews(Image([226, 237, 250, 250, 250]), default));
        var glyphs = new Raster(80, 28, Enumerable.Range(0, 80*28)
            .SelectMany(i => {
                var x = i % 80; var y = i / 80;
                byte b = (byte)(y is >= 6 and <= 21 && x is > 5 and < 70 && x % 9 < 4
                    ? x % 9 == 0 ? 236 : 224 : 250);
                return new byte[] { b, b, b, 255 };
            }).ToArray());
        var pair = AdaptiveFieldRecovery.MakeViews(glyphs, default);
        Assert.NotNull(pair);
        Assert.False(pair!.Value.Linear.Pixels.SequenceEqual(pair.Value.Binary.Pixels));
    }

    [Fact]
    public void BudgetsArePerDocumentAndPerFieldAndDoNotReadStrongEvidence()
    {
        var planner = new AdaptiveFieldRecovery(null);
        int renders = 0;
        var empty = new Raster(4,4,new byte[64]);
        RecoveryResult Attempt(int page, OcrReading reading) =>
            planner.TryRead(page, 0, Area.Full, true, reading, t => { renders++; return empty; },
                (_, _) => throw new InvalidOperationException("unexpected model call"), default);
        Attempt(1, Reading("X.3", .99));
        Assert.Equal(0, renders);
        Attempt(1, OcrReading.Empty);
        Attempt(1, OcrReading.Empty);
        for (int i = 2; i < 16; i++) Attempt(i, OcrReading.Empty);
        Assert.Equal(AdaptiveFieldRecovery.MaxFields, renders);
        var cancelled = new CancellationToken(true);
        Assert.Throws<OperationCanceledException>(() => planner.TryRead(9, 0, Area.Full, true, OcrReading.Empty,
            _ => empty, (_, _) => OcrReading.Empty, cancelled));
    }

    [Fact]
    public void FailedOptionalRenderPreservesBaseline()
    {
        var baseline = Reading("А.1", .35);
        var recovered = new AdaptiveFieldRecovery(null).TryRead(1, 0, Area.Full, true, baseline,
            _ => throw new IOException("unavailable"), (_, _) => OcrReading.Empty, default);
        Assert.Equal(baseline, recovered.Reading);
    }

    [Fact]
    public void NewlyRecoveredNameCannotInferACharacterInTheDesignation()
    {
        var c = new Candidate("ТТ.222 СВ", "Сборочный чертеж", 1, 0, new(Area.Full, Area.Full), "OCR")
            { DesignationFromOcr = true, LiteralRecoveryName = true };
        Assert.Equal("ТТ.222 СВ", DrawingAnalyzer.CorrectAssemblySuffix(c).Designation);
        Assert.Equal("ТТ.222 СБ", DrawingAnalyzer.CorrectAssemblySuffix(c with { LiteralRecoveryName = false }).Designation);
    }

    [Fact]
    public void MergingRegionsKeepsTheQualityAndConflictOfEachSelectedField()
    {
        var c = new Candidate("А.1", "Корпус", 1, 0, new(Area.Full, Area.Full), "OCR") {
            DesignationConfidence = .35, DesignationScore = .31, NameConfidence = .99, NameOcrScore = .98 };
        var other = c with { Designation = "Б.2", Name = "Кожух", DesignationConfidence = .90,
            DesignationScore = .91, NameConfidence = .82, NameOcrScore = .81,
            LiteralRecoveryName = true, NameConflict = true };
        var result = DrawingAnalyzer.WithEvidence(c, other, name: true, adaptive: true);
        Assert.Equal(.35, result.OcrConfidence);
        Assert.Equal(1.12, result.OcrScore!.Value, 8);
        Assert.True(result.NameConflict);
        Assert.True(result.LiteralRecoveryName);
        Assert.Equal(c.Designation, result.Designation);
        Assert.Equal(other.Name, result.Name);
        Assert.False(DrawingAnalyzer.WithEvidence(c, other, name: false, adaptive: true).AdaptiveConflict);
    }

    [Fact]
    public void FadedNameWithTrulyBlankDesignationIsAPartialForReview()
    {
        var path = Path.Combine(AppContext.BaseDirectory, "scan-form1-faded-partial.pdf");
        var result = new DrawingAnalyzer().Analyze(path, new() { AdaptiveOcr = true }, default);
        Assert.Equal(RecognitionStatus.Review, result.Status);
        var candidate = Assert.Single(result.Candidates);
        Assert.Equal("", candidate.Designation);
        Assert.Equal("Корпус основной", candidate.Name, ignoreCase: true);
        Assert.False(candidate.Verified);
    }

    [Fact]
    public void FadedGeometryNeverSchedulesAPhysicalRotationOrAcceptsASheetNumber()
    {
        var row = new DocumentRow("unused-synthetic.pdf");
        row.PageRotations[1] = 2;
        var c = new Candidate("А.1", "Корпус", 1, 3, new(Area.Full, Area.Full), "OCR", .91)
            { PreviewOnlyGeometry = true, SheetNumber = 19, DesignationConflict = true };
        row.Use(c);
        Assert.Equal(2, row.PageRotations[1]);
        Assert.NotEqual("19", row.SheetNumberText);
        Assert.Contains("расходятся", row.Diagnostic);
        Assert.False(row.Confirmed);
    }

    [Fact]
    public void SidewaysFadedFrameIsPreviewOnlyThroughTheFullAnalysisAndPreparationPath()
    {
        var path = Path.Combine(AppContext.BaseDirectory, "scan-form1-faded-rules-sideways.pdf");
        var analyzer = new DrawingAnalyzer();
        var options = new RecognitionOptions { ReadSheetNumber = true, DetectPageAlignment = true };
        var baseline = analyzer.Analyze(path, options, default);
        var recovered = analyzer.Analyze(path, options with { AdaptiveOcr = true }, default);
        var c = Assert.Single(recovered.Candidates);
        Assert.True(c.PreviewOnlyGeometry);
        Assert.False(c.Verified);
        Assert.NotEqual(0, c.Turn);
        Assert.Equal(RecognitionStatus.Review, recovered.Status);
        Assert.Null(c.SheetNumber);
        Assert.False(recovered.PageTurns!.ContainsKey(1));
        var view = new MainViewModel(Path.Combine(Path.GetTempPath(), "unused-adaptive-test-settings.json"));
        var off = view.PrepareScanPages(path, baseline, new HashSet<int>(), new Dictionary<int,int>(), default);
        var on = view.PrepareScanPages(path, recovered, new HashSet<int>(), new Dictionary<int,int>(), default);
        Assert.Equal(off.Edits.OrderBy(p => p.Key), on.Edits.OrderBy(p => p.Key));
        Assert.Equal(baseline.SourceHash, RenameService.Hash(path));
        Assert.Equal(baseline.SourceHash, recovered.SourceHash);
    }

    [Fact]
    public void FadedSyntheticFormHasNoReadyPromotionAndDoesNotMutateSource()
    {
        var path = Path.Combine(AppContext.BaseDirectory, "scan-form1-faded-fields.pdf");
        var hash = RenameService.Hash(path);
        var analyzer = new DrawingAnalyzer();
        var plain = analyzer.Analyze(path, new(), default);
        var test = analyzer.Analyze(path, new() { AdaptiveOcr = true }, default);
        Assert.DoesNotContain(plain.Candidates, c => c.Designation == "АБВГ.123456.001" && c.Name == "Корпус основной");
        var candidate = Assert.Single(test.Candidates);
        Assert.Equal("АБВГ.123456.001", candidate.Designation);
        Assert.Equal("Корпус основной", candidate.Name, ignoreCase: true);
        Assert.Equal(RecognitionStatus.Review, test.Status);
        Assert.False(candidate.Verified);
        Assert.Equal(hash, RenameService.Hash(path));
    }
}
