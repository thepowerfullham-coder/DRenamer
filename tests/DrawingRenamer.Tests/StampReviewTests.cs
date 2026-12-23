namespace DrawingRenamer.Tests;

public sealed class StampReviewTests
{
    private static readonly FieldRegions Cells = new(new(.20, .30, .30, .08), new(.20, .45, .35, .14),
        new(.14, .23, .70, .42));
    private static Candidate Read(string designation = "КЛ-79.26", string name = "Крышка", double d = .995, double n = .96,
        int p = 2, int turn = 1) => new(designation, name, p, turn, Cells, "OCR", Math.Min(d, n))
        {
            Template = TitleTemplate.Defaults[0], StampGeometry = StampGeometry.Grid, DesignationFromOcr = true,
            OcrDesignationReading = DesignationReading.FromOcr(designation, d, d), NameOcrConfidence = n, NameOcrScore = n,
            OcrScore = d + n
        };
    private static Candidate Noisy => Read("Ф", "Примечание", .51, .70, 1, 3);

    [Fact]
    public void RecommendsOnlyWithIndependentGeometricAsymmetryRegardlessOfPageOrRotation()
    {
        var later = Read();
        (int, int)[] layouts = [(1, 3), (2, 1), (1, 0)];
        Assert.Same(later, StampReview.Suggest([Noisy, later], layouts));
        Assert.Same(later, StampReview.Suggest([later, Noisy], layouts));
        Assert.Null(StampReview.Suggest([Noisy, later], [(1, 3), (2, 1)]));
        Assert.Null(StampReview.Suggest([Noisy, later], [(1, 0), (2, 1)]));
        Assert.Null(StampReview.Suggest([Noisy, later], [.. layouts, (2, 0)]));
        Assert.Null(StampReview.Suggest([Noisy with { Page = 2 }, later], [(2, 1), (2, 3)]));
    }

    [Theory]
    [InlineData("A", "A", .98)]
    [InlineData("123", "7", .97)]
    [InlineData("AB.COVER", "HOUSING", .96)]
    [InlineData("БР-51.2", "Рама", .41)]
    public void ARealCompetingPairCannotBeDiscardedForBeingShortOrOnAnotherPage(string d, string n, double confidence)
    {
        var other = Read(d, n, confidence, confidence, 1, 3);
        Assert.Null(StampReview.Suggest([Read(), other], [(1, 0), (1, 3), (2, 1)]));
        Assert.Null(StampReview.Suggest([Read(), other], [(1, 3), (2, 1)]));
    }

    [Fact]
    public void NativeTextFittedCompetitorCustomRegionOrLowConfidenceWinnerMustAbstain()
    {
        var winner = Read();
        var other = Noisy;
        (int, int)[] grid = [(1, 0), (1, 3), (2, 1)];
        Assert.Null(StampReview.Suggest([winner, other with { StampGeometry = StampGeometry.Fitted }], grid));
        Assert.Null(StampReview.Suggest([winner, other with { NameOcrConfidence = null }], grid));
        Assert.Null(StampReview.Suggest([winner, other with { OcrDesignationReading = null }], grid));
        Assert.Null(StampReview.Suggest([winner with { StampGeometry = StampGeometry.Unknown }, other], grid));
        Assert.Null(StampReview.Suggest([winner with { Template = TitleLocator.RightContinuation }, other], grid));
        Assert.Null(StampReview.Suggest([winner with { Template = winner.Template! with { PageTurn = 1 } }, other], grid));
        Assert.Null(StampReview.Suggest([winner with { NameOcrConfidence = .5 }, other], grid));
        Assert.Null(StampReview.Suggest([winner with { Turn = -3 }, other], grid));
        Assert.Null(StampReview.Suggest([winner with { Regions = Cells with { Name = new(0,0,.1,.1) } }, other], grid));
        Assert.Null(StampReview.Suggest([winner, other, Read(p: 3)], [..grid, (3,1)]));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void PartialFieldRequiresExactAgreementInSeparateInkFitInsideTheSameCell(bool designation)
    {
        var d = designation ? Read("ОЛ-4", "", .97, 0) : Read("", "Опора", 0, .98);
        var located = new LocatedTitle(d.Template!, Cells.TitleBlock!.Value.Rotate(d.Turn), d.Turn, true);
        d = d with { Regions = Cells with { TitleBlock = located.PageFrame } };
        var field = designation ? Cells.Designation : Cells.Name;
        var fitted = d with { StampGeometry = StampGeometry.Fitted, Regions = designation
            ? Cells with { Designation = field.Inset(.1) } : Cells with { Name = field.Inset(.1) } };
        (int, int)[] grid = [(d.Page, d.Turn)];
        StampFieldHint? Hint(IReadOnlyList<Candidate> raw, IReadOnlyList<Candidate> fits) =>
            StampReview.AgreedField(raw, fits, grid, [located]);
        Assert.Equal(new StampFieldHint(d.Page, designation, designation ? d.Designation : d.Name), Hint([d], [fitted]));
        Assert.Null(Hint([d], []));
        Assert.Null(Hint([d], [fitted with { Regions = Cells }]));
        Assert.Null(Hint([d], [fitted with { Page = d.Page + 1 }]));
        Assert.Null(Hint([d], [fitted with { Turn = 0 }]));
        Assert.Null(Hint([d], [fitted with { Template = TitleTemplate.Defaults[1] }]));
        var neighbor = designation ? Cells with { Designation = Cells.Name } : Cells with { Name = Cells.Designation };
        Assert.Null(Hint([d], [fitted with { Regions = neighbor }]));
        var disagreement = designation ? fitted with { Designation = "OЛ-4" } : fitted with { Name = "Oпора" };
        Assert.Null(Hint([d], [fitted, disagreement]));
        Assert.Null(Hint([d, Read("Л-6", "Р", .99, .32)], [fitted]));
        Assert.Null(StampReview.AgreedField([d], [fitted], [..grid, (d.Page, 3)], [located]));
        Assert.Null(StampReview.AgreedField([d], [fitted], grid, []));
        Assert.Null(StampReview.AgreedField([d], [fitted], grid,
            [located, located with { Frame = located.Frame with { X = located.Frame.X + .004 } }]));
    }

    [Fact]
    public void FittedRetryKeepsLegacyFieldChoicesAndCarriesTheirEvidence()
    {
        var fitted = Read("МК251", "Балка", .66, .72);
        var direct = Read("МК.251", "Панель", .95, .98) with { Regions = Cells with { Name = Cells.Name.Inset(.12) } };
        var chosen = DrawingAnalyzer.RefineFittedFields(fitted, [direct]);
        Assert.Equal(direct.Designation, chosen.Designation);
        Assert.Equal(direct.OcrDesignationReading, chosen.OcrDesignationReading);
        Assert.Equal(direct.Name, chosen.Name);
        Assert.Equal(direct.NameOcrConfidence, chosen.NameOcrConfidence);
        Assert.Equal(.95, chosen.FieldConfidence);
        Assert.Equal(.66, chosen.OcrConfidence); // Keep the historical admission floor separate.
        var native = fitted with { DesignationFromOcr = false, OcrDesignationReading = null, NameOcrConfidence = null, NameOcrScore = 0 };
        var selected = DrawingAnalyzer.RefineFittedFields(native, [direct]);
        Assert.Equal(direct.Designation, selected.Designation);
        Assert.Equal(direct.Name, selected.Name);
        Assert.Equal(direct.FieldConfidence, selected.FieldConfidence);
        Assert.Null(DrawingAnalyzer.RefineFittedFields(native, []).FieldConfidence);
    }

    [Fact]
    public async Task DisplayedPairKeepsCropsAndManualAlternativesAndNeedsIndividualConfirmation()
    {
        var dir = Directory.CreateTempSubdirectory("stamp-suggest-");
        try
        {
            var path = Path.Combine(dir.FullName, "synthetic.pdf");
            File.WriteAllText(path, "synthetic content");
            var model = new MainViewModel(Path.Combine(dir.FullName, "settings.json"));
            await model.AddDocumentsAsync([path]);
            var row = Assert.Single(model.Rows);
            var proposed = Read(); var rival = Noisy;
            var hash = RenameService.Hash(path);
            Assert.True(row.ObserveVersion(hash));
            var crop = new PageCrop("А4", 210, 297, Area.Full, 0, false);
            row.PageRotations[proposed.Page] = 2;
            row.PendingPageCrops[proposed.Page] = crop;
            Candidate[] c = [rival, proposed];
            var r = new RecognitionResult(RecognitionStatus.Review, 2, c, "Проверьте варианты.")
                { SourceHash = hash, SuggestedStamp = proposed };
            row.Apply(r);
            Assert.True(row.CanInsertStampSuggestion);
            Assert.Empty(row.Designation);
            Assert.Empty(row.DocumentName);
            Assert.Contains(proposed.Designation, row.Diagnostic);
            Assert.Contains("не исключены", row.Diagnostic);
            await model.ConfirmIncludedAsync();
            Assert.False(row.Confirmed);
            Assert.True(row.InsertStampSuggestion());
            Assert.False(row.CanInsertStampSuggestion);
            Assert.False(row.InsertStampSuggestion());
            Assert.Equal(proposed.Designation, row.Designation);
            Assert.Equal(proposed.Name, row.DocumentName);
            Assert.Same(c, row.Candidates);
            Assert.Null(row.SelectedCandidate);
            Assert.False(row.Confirmed);
            Assert.Equal("Проверить", row.Status);
            Assert.Equal("", row.SheetNumberText);
            Assert.Same(crop, row.PendingPageCrops[proposed.Page]);
            Assert.Equal(2, row.PageRotations[proposed.Page]);
            Assert.False(row.MergeEligible);
            Assert.Contains("отдельно", row.WithReviewNote("Проверьте обрезку."));
            await model.ConfirmIncludedAsync();
            Assert.False(row.Confirmed);
            await model.ConfirmAsync(row);
            Assert.True(row.Confirmed);
            Assert.False(row.NeedsStampReview);
            row.Apply(r);
            row.Designation = "Моё";
            Assert.False(row.InsertStampSuggestion()); // Never overwrite an operator's draft.
            row.Apply(r);
            row.Use(rival);
            Assert.False(row.InsertStampSuggestion());
            Assert.Same(rival, row.SelectedCandidate);
            Assert.False(row.NeedsStampReview);
            Assert.Equal(rival.Turn, row.PageRotations[rival.Page]);
            row.InvalidateVersion();
            Assert.False(row.NeedsStampReview);
            Assert.Empty(row.Designation);
            Assert.Empty(row.DocumentName);
        }
        finally { dir.Delete(recursive: true); }
    }

    [Theory]
    [InlineData("A", "A")]
    [InlineData("123", "7")]
    [InlineData("AB.COVER", "HOUSING")]
    public void WeakRealShortRivalWithConflictingGridIsNeverAutoSelectedOrMerged(string d, string n)
    {
        var later = Read();
        var real = Read(d, n, .51, .70, 1, 3);
        Candidate[] c = [later, real];
        var r = new RecognitionResult(RecognitionStatus.Review, 2, c, "Есть варианты.")
            { SourceHash = "fingerprint", SuggestedStamp = StampReview.Suggest(c, [(2,1), (1,3), (1,0)]) };
        var row = new DocumentRow("synthetic.pdf");
        row.Apply(r);
        Assert.Null(row.SelectedCandidate);
        Assert.False(row.Confirmed);
        Assert.False(row.MergeEligible);
        Assert.Empty(row.Request.Designation);
        Assert.Empty(row.Request.Name);
        Assert.Empty(row.NewName);
        Assert.Empty(row.PageRotations);
        Assert.Equal(c, row.Candidates);
        row.Use(real);
        Assert.Equal(d, row.Designation);
        Assert.Equal(n, row.DocumentName);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void PartialHelpCannotRenameConfirmGroupOrAlterRotationOrCrops(bool designation)
    {
        var row = new DocumentRow("synthetic.pdf");
        Assert.True(row.ObserveVersion("hash"));
        row.PageRotations[1] = 3;
        var crop = new PageCrop("А4", 210, 297, Area.Full, 0, false);
        row.PendingPageCrops[1] = crop;
        var hint = new StampFieldHint(1, designation, designation ? "АБ-9" : "Рычаг");
        row.Apply(new(RecognitionStatus.Missing, 1, [], "Графы не распознаны.") { SourceHash = "hash", FieldHint = hint });
        Assert.Contains(hint.Text, row.Diagnostic);
        Assert.Contains(hint.Text, row.WithReviewNote("Проверьте ориентацию."));
        Assert.Empty(row.Candidates);
        Assert.Null(row.SelectedCandidate);
        Assert.False(row.Confirmed);
        Assert.False(row.Confirm("hash"));
        Assert.Empty(row.Request.Designation);
        Assert.Empty(row.Request.Name);
        Assert.Empty(row.NewName);
        Assert.False(row.HasDesignation);
        Assert.Equal(3, row.PageRotations[1]);
        Assert.Same(crop, row.PendingPageCrops[1]);
        row.InvalidateVersion("new");
        Assert.DoesNotContain(hint.Text, row.Diagnostic);
    }
}
